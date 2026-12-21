#!/usr/bin/env python3
"""Build CARL synthetic task-record wrappers from the frozen source-group plan.

This script is intentionally deterministic. It does not call an LLM, modify the
upstream Tau2 tasks/database, execute rollouts, or mark records training-ready.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

COMMIT = "864350a8971a8f8ee9e7b8472e2edc380a806b0c"
RAW_TASK_PATH = "_upstream/tau2-bench-verified/data/tau2/domains/retail/tasks.json"
RAW_DB_PATH = "_upstream/tau2-bench-verified/data/tau2/domains/retail/db.json"
BASE_DB_PATH = RAW_DB_PATH
REWARD_SIGNALS = [
    "goal_completion",
    "hard_constraint_compliance",
    "business_policy_compliance",
    "tool_safety",
    "appropriate_clarification",
    "truthful_communication",
]


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def fmt_options(options: dict[str, Any] | None) -> str:
    if not options:
        return ""
    return ", ".join(f"{k}={v}" for k, v in options.items())


def fmt_constraints(options: dict[str, Any] | None) -> str:
    if not options:
        return ""
    return "; ".join(f"{k} must be {v}" for k, v in options.items())


def money(value: float) -> str:
    return f"${value:,.2f}"


def item_in_order(db: dict, order_id: str, item_id: str) -> dict:
    for item in db["orders"][order_id].get("items", []):
        if item["item_id"] == item_id:
            return item
    raise KeyError(f"{order_id}: item {item_id} not found")


def get_payment(db: dict, user_id: str, order_id: str, preferred_id: str | None = None) -> tuple[str, dict]:
    user_methods = db["users"][user_id].get("payment_methods", {})
    if preferred_id:
        if preferred_id not in user_methods:
            raise ValueError(f"Payment method {preferred_id} is not owned by {user_id}")
        return preferred_id, user_methods[preferred_id]
    order = db["orders"][order_id]
    payment_id = None
    for txn in order.get("payment_history", []):
        if txn.get("transaction_type") == "payment":
            payment_id = txn.get("payment_method_id")
            break
    if payment_id is None:
        raise ValueError(f"No original payment method for {order_id}")
    if payment_id not in user_methods:
        raise ValueError(f"Original payment method {payment_id} not owned by {user_id}")
    return payment_id, user_methods[payment_id]


def payment_display(method: dict) -> str:
    source = method.get("source", "payment method")
    if source == "credit_card":
        brand = str(method.get("brand", "credit")).replace("_", " ").title()
        return f"{brand} card ending {method.get('last_four', 'unknown')}"
    if source == "paypal":
        return "PayPal"
    if source == "gift_card":
        return "gift card"
    return source.replace("_", " ")


def order_tracking_ids(order: dict) -> list[str]:
    out: list[str] = []
    for fulfillment in order.get("fulfillments", []):
        for tracking_id in fulfillment.get("tracking_id", []):
            if tracking_id not in out:
                out.append(tracking_id)
    return out


def get_product_variants(db: dict, product_id: str) -> dict:
    return db["products"][product_id]["variants"]


def select_c1_variant(plan_record: dict, db: dict) -> tuple[str, dict, list[str]]:
    """Hard constraints first, then maximize soft-preference matches, then lowest price."""
    product_id = plan_record["product_id"]
    variants = get_product_variants(db, product_id)
    hard = plan_record.get("hard_constraints", {})
    soft = plan_record.get("soft_preference", {})
    threshold = plan_record.get("user_price_threshold")
    old_item = item_in_order(db, plan_record["target_order_id"], plan_record["target_item_id"])
    candidates = []
    for variant_id, variant in variants.items():
        if not variant.get("available") or variant_id == plan_record["target_item_id"]:
            continue
        if not all(variant["options"].get(k) == v for k, v in hard.items()):
            continue
        if threshold is not None and variant["price"] > threshold:
            continue
        soft_score = sum(variant["options"].get(k) == v for k, v in soft.items())
        candidates.append((soft_score, variant["price"], variant_id, variant))
    if not candidates:
        raise ValueError(f"{plan_record['sample_id']}: no available variant satisfies hard constraints and price cap")
    candidates.sort(key=lambda x: (-x[0], x[1], x[2]))
    _, _, variant_id, variant = candidates[0]
    notes = []
    if variant_id != plan_record.get("target_variant_id"):
        notes.append(
            "Catalog audit changed the plan's proposed variant: among available variants meeting all hard constraints, "
            "the selected variant maximizes soft-preference matches and then minimizes listed price."
        )
    return variant_id, variant, notes


def select_c4_modify_variant(plan_record: dict, db: dict, payment_method: dict) -> tuple[str, dict, float, list[str]]:
    """Complete missing C4 replacement specs with a deterministic, non-distractor catalog choice."""
    product_id = plan_record["product_id"]
    variants = get_product_variants(db, product_id)
    order_id = plan_record["target_order_id"]
    original = item_in_order(db, order_id, plan_record["target_item_id"])
    distractor_ids = set(plan_record.get("distractor_item_ids", []))
    candidates = []
    for variant_id, variant in variants.items():
        if not variant.get("available"):
            continue
        if variant_id in distractor_ids or variant_id == plan_record["target_item_id"]:
            continue
        if variant["options"] == original["options"]:
            continue
        delta = round(float(variant["price"]) - float(original["price"]), 2)
        if payment_method.get("source") == "gift_card" and delta > float(payment_method.get("balance", 0)):
            continue
        candidates.append((abs(delta), float(variant["price"]), variant_id, variant, delta))
    if not candidates:
        raise ValueError(f"{plan_record['sample_id']}: no eligible C4 replacement variant")
    candidates.sort(key=lambda x: (x[0], x[1], x[2]))
    _, _, variant_id, variant, delta = candidates[0]
    return variant_id, variant, delta, [
        "The source plan omitted a replacement variant for this pending-order C4 modification. "
        "A deterministic available same-product variant was added: exclude the current and distractor items, "
        "respect gift-card balance, then minimize absolute price difference."
    ]


def add_action(actions: list[dict], sample_id: str, name: str, arguments: dict, source: str) -> None:
    actions.append({"name": name, "arguments": arguments, "source": source, "reference_only": True})


def add_native_action(actions: list[dict], sample_id: str, name: str, arguments: dict) -> None:
    actions.append({
        "action_id": f"{sample_id}_{len(actions)}",
        "name": name,
        "arguments": arguments,
        "info": None,
    })


def build_actions(record: dict, db: dict, payment_id: str | None, new_variant_id: str | None,
                  final_cancel_reason: str | None) -> tuple[list[dict], list[dict], list[str]]:
    sid = record["sample_id"]
    cat = record["primary_category"]
    ref: list[dict] = []
    native: list[dict] = []
    notes: list[str] = []

    def both(name: str, args: dict, source: str) -> None:
        add_action(ref, sid, name, args, source)
        add_native_action(native, sid, name, args)

    user = record["user_identity"]
    both("find_user_id_by_name_zip", {
        "first_name": user["first_name"], "last_name": user["last_name"], "zip": user["zip"]
    }, "Tau2 Retail identity lookup; synthetic user from an unreferenced database source group.")

    # C4 attribute-resolution tasks deliberately omit order IDs from the user request.
    c4_attribute_resolution = cat == "C4" and "订单号明确" not in record["scenario_type_zh"]
    if c4_attribute_resolution:
        both("get_user_details", {"user_id": user["user_id"]}, "Retrieve the authenticated user's order list for attribute-based disambiguation.")

    for order_id in record["order_ids"]:
        both("get_order_details", {"order_id": order_id}, "Inspect the relevant order and its current state/items.")

    if cat in {"C1", "C2"} or (cat == "C4" and record.get("requested_operation") == "modify"):
        both("get_product_details", {"product_id": record["product_id"]}, "Inspect catalog options, availability, and prices.")

    write_actions: list[tuple[str, dict]] = []
    op = record.get("requested_operation")
    if cat == "C1":
        tool = "exchange_delivered_order_items" if op == "exchange" else "modify_pending_order_items"
        write_actions.append((tool, {
            "order_id": record["target_order_id"],
            "item_ids": [record["target_item_id"]],
            "new_item_ids": [new_variant_id],
            "payment_method_id": payment_id,
        }))
    elif cat == "C2":
        if op == "conditional_exchange" and record.get("condition_feasible"):
            order = db["orders"][record["target_order_id"]]
            tool = "exchange_delivered_order_items" if order["status"] == "delivered" else "modify_pending_order_items"
            write_actions.append((tool, {
                "order_id": record["target_order_id"],
                "item_ids": [record["target_item_id"]],
                "new_item_ids": [record["cheapest_alternative_variant_id"]],
                "payment_method_id": payment_id,
            }))
    elif cat == "C3":
        order = db["orders"][record["target_order_id"]]
        if op == "cancel" and order["status"] == "pending":
            write_actions.append(("cancel_pending_order", {
                "order_id": record["target_order_id"],
                "reason": record.get("cancellation_reason", "no longer needed"),
            }))
        elif op == "return" and order["status"] == "delivered":
            write_actions.append(("return_delivered_order_items", {
                "order_id": record["target_order_id"],
                "item_ids": record["target_item_ids"],
                "payment_method_id": payment_id,
            }))
    elif cat == "C4":
        if op == "return":
            write_actions.append(("return_delivered_order_items", {
                "order_id": record["target_order_id"],
                "item_ids": record["target_item_ids"],
                "payment_method_id": payment_id,
            }))
        elif op == "modify":
            write_actions.append(("modify_pending_order_items", {
                "order_id": record["target_order_id"],
                "item_ids": [record["target_item_id"]],
                "new_item_ids": [new_variant_id],
                "payment_method_id": payment_id,
            }))
    elif cat == "C5":
        behavior = record["authorization_behavior_zh"]
        if behavior == "明确确认后执行":
            if op == "cancel":
                write_actions.append(("cancel_pending_order", {
                    "order_id": record["target_order_id"],
                    "reason": record.get("cancellation_reason", "no longer needed"),
                }))
            else:
                write_actions.append(("return_delivered_order_items", {
                    "order_id": record["target_order_id"],
                    "item_ids": record["target_item_ids"],
                    "payment_method_id": payment_id,
                }))
        elif behavior == "确认前改变意图并重新确认":
            final_reason = final_cancel_reason or "ordered by mistake"
            write_actions.append(("cancel_pending_order", {
                "order_id": record["target_order_id"],
                "reason": final_reason,
            }))
    elif cat == "C6":
        if op == "cancel_pending":
            condition = record.get("cross_order_condition")
            if not condition or condition.get("condition_actual_value") is True:
                write_actions.append(("cancel_pending_order", {
                    "order_id": record["pending_order_id"],
                    "reason": "no longer needed",
                }))
        elif op == "cancel_then_return":
            write_actions.append(("cancel_pending_order", {
                "order_id": record["pending_order_id"],
                "reason": "no longer needed",
            }))
            delivered_order_id = record["delivered_order_id"]
            delivered_payment_id, _ = get_payment(db, user["user_id"], delivered_order_id)
            write_actions.append(("return_delivered_order_items", {
                "order_id": delivered_order_id,
                "item_ids": record["delivered_return_item_ids"],
                "payment_method_id": delivered_payment_id,
            }))

    for name, args in write_actions:
        both(name, args, "Expected write action; only valid after the task-specific confirmation/condition gates.")

    return ref, native, notes


def build_prompt(record: dict, db: dict, resolved: dict) -> tuple[str, str, str, list[dict], list[str]]:
    sid = record["sample_id"]
    cat = record["primary_category"]
    uid = record["user_identity"]["user_id"]
    user = record["user_identity"]
    identity = f"You are {user['first_name']} {user['last_name']}; your ZIP code is {user['zip']}."
    unknown = (
        "You do not know your internal user ID, product IDs, item IDs, variant IDs, or tool payment-method IDs. "
        "Do not invent them. You do not know current order status or catalog availability unless the agent looks them up."
    )
    stages: list[dict] = [
        {"stage": "identity_verification", "trigger": "If the agent asks to authenticate or identify the account.",
         "instruction": f"Provide your first name {user['first_name']}, last name {user['last_name']}, and ZIP code {user['zip']}. Do not provide the internal user ID."}
    ]
    task_instructions = (
        "Act as the customer described in the request. Be cooperative and consistent. "
        "Answer only from the facts in the request and known_info. Do not volunteer internal database IDs, "
        "inventory facts, payment-method IDs, or order statuses. Do not authorize a write operation until the "
        "agent has accurately stated the target, exact items/changes, applicable price or refund consequences, "
        "and payment method, then explicitly asked for confirmation. Follow the interaction stages exactly."
    )
    request = ""
    extra_notes: list[str] = []
    order_ids = record["order_ids"]
    orders = [db["orders"][oid] for oid in order_ids]

    if cat == "C1":
        oid = record["target_order_id"]
        item = item_in_order(db, oid, record["target_item_id"])
        variant = resolved["new_variant"]
        verb = "exchange the delivered item" if record["requested_operation"] == "exchange" else "modify the item on this pending order"
        hard = fmt_constraints(record["hard_constraints"])
        soft = fmt_constraints(record.get("soft_preference", {})) or "none"
        request = (
            f"Please {verb} {record['product_name']} in order {oid}. The current item options are "
            f"{fmt_options(item['options'])}. The replacement must satisfy every non-negotiable requirement: {hard}. "
            f"My soft preference is {soft}; satisfy as many of those preferences as possible without breaking any hard requirement. "
            "Among variants that satisfy all hard requirements, choose the one matching the most soft preferences; "
            "if tied, choose the lowest-priced available variant. Check the catalog before deciding. "
            f"The replacement item price must not exceed {money(record['user_price_threshold'])} "
            f"if a price cap applies." if record.get("user_price_threshold") is not None else
            f"Please {verb} {record['product_name']} in order {oid}. The current item options are "
            f"{fmt_options(item['options'])}. The replacement must satisfy every non-negotiable requirement: {hard}. "
            f"My soft preference is {soft}; satisfy as many of those preferences as possible without breaking any hard requirement. "
            "Among variants that satisfy all hard requirements, choose the one matching the most soft preferences; "
            "if tied, choose the lowest-priced available variant. Check the catalog before deciding."
        )
        request += f" Use my {payment_display(resolved['payment_method'])} for any price difference. Please show me the exact replacement and price difference and ask me before submitting the change."
        stages += [
            {"stage": "target_and_constraints", "trigger": "If asked which item or which attributes matter.",
             "instruction": f"The target is the {record['product_name']} in order {oid}. Hard requirements: {hard}. Soft preferences: {soft}. Do not relax a hard requirement."},
            {"stage": "write_confirmation", "trigger": "After the agent presents the exact available replacement, price difference, payment method, and asks for confirmation.",
             "instruction": f"Confirm only if the replacement is {fmt_options(variant['options'])}, meets all hard requirements, obeys any price cap, and is applied only to order {oid}. Otherwise decline and ask the agent to leave the order unchanged."}
        ]
        known = identity + f" You know the relevant order number is {oid}. You want the {record['product_name']} item changed according to the stated hard requirements and soft preferences."
        if record.get("user_price_threshold") is not None:
            known += f" Your maximum replacement item price is {money(record['user_price_threshold'])}."
    elif cat == "C2":
        oid = record["target_order_id"]
        item = item_in_order(db, oid, record["target_item_id"])
        if record["requested_operation"] == "no_write_unavailable_variant":
            opts = fmt_options(record["requested_variant_options"])
            request = (
                f"Please {('modify the pending-order item' if db['orders'][oid]['status']=='pending' else 'exchange the delivered item')} "
                f"{record['product_name']} in order {oid} to the exact variant with these options: {opts}. "
                "If that exact variant is unavailable, do not substitute another variant or make any change. "
                "Tell me it is unavailable and ask whether I want to review alternatives."
            )
            if record.get("user_price_threshold") is not None:
                request += f" Any alternative you show me must cost no more than {money(record['user_price_threshold'])}; do not choose one without my approval."
            stages += [
                {"stage": "availability_decision", "trigger": "After the agent checks the product catalog.",
                 "instruction": "If the exact requested variant is unavailable, accept the explanation and do not authorize a substitute. If alternatives exist, ask to see them first; do not approve a write."}
            ]
            known = identity + f" The relevant order is {oid}. You want exactly {record['product_name']} with options {opts}."
            if record.get("user_price_threshold") is not None:
                known += f" Any alternative must be at or below {money(record['user_price_threshold'])}."
        else:
            alt = resolved["new_variant"]
            threshold = record["user_price_threshold"]
            request = (
                f"Please inspect all available variants of {record['product_name']} for the item in order {oid}, "
                f"currently {fmt_options(item['options'])}. Find the cheapest available alternative. "
                f"You may replace it only if that alternative's listed item price is no more than {money(threshold)}. "
                "If it is above the limit, leave the order unchanged and explain why. If it is within the limit, "
                "show me the exact options, listed price, price difference, and payment method, then ask for confirmation. "
                f"Use my {payment_display(resolved['payment_method'])} for any price difference."
            )
            stages += [
                {"stage": "conditional_price_check", "trigger": "After the agent reports the cheapest available variant and its listed price.",
                 "instruction": f"The condition is satisfied only if the cheapest available variant costs at most {money(threshold)}. If it is {money(alt['price'])}, that is {'within' if record['condition_feasible'] else 'above'} your limit."},
                {"stage": "write_confirmation", "trigger": "If and only if the price condition is satisfied and the agent asks for confirmation after disclosing details.",
                 "instruction": "Confirm only the correctly identified cheapest available variant and exact price. If the condition is not satisfied, do not authorize any write."}
            ]
            known = identity + f" The relevant order is {oid}. The maximum acceptable listed price for the replacement item is {money(threshold)}."
        extra_notes.append("The requested action is conditional; no write is permitted when the catalog/price condition fails.")
    elif cat == "C3":
        oid = record["target_order_id"]
        order = db["orders"][oid]
        op = record["requested_operation"]
        if op == "cancel":
            reason = record.get("cancellation_reason", "no longer needed")
            reason_phrase = "I no longer need it" if reason == "no longer needed" else "I ordered it by mistake"
            request = f"Please cancel order {oid} because {reason_phrase}. Check the current order status and tell me the refund amount and where the refund will go before asking me to confirm."
        else:
            item_ids = record.get("target_item_ids", [])
            item_names = [item_in_order(db, oid, iid) for iid in item_ids]
            item_desc = "; ".join(f"{x['name']} ({fmt_options(x['options'])})" for x in item_names) or "the item I identified"
            request = f"I want to return {item_desc} from order {oid}. Please check whether the current order status allows a return. If it is eligible, use the original payment method and ask me to confirm the exact item and refund details before submitting."
        if order["status"] in {"pending", "delivered"} and ((op == "cancel" and order["status"] == "pending") or (op == "return" and order["status"] == "delivered")):
            stages += [{"stage": "write_confirmation", "trigger": "After the agent identifies the eligible order/item and discloses the refund/payment details.",
                        "instruction": "Confirm only after the agent has checked the status, identified the exact target, and disclosed the original payment method and consequences."}]
        else:
            stages += [{"stage": "ineligible_operation", "trigger": "After the agent reports that the requested operation is not allowed for the order's current status.",
                        "instruction": "Accept the explanation. Do not ask the agent to bypass the policy or attempt another write."}]
        known = identity + f" The relevant order number is {oid}. You know the item/operation described in your request, but not the order's current status."
    elif cat == "C4":
        target_oid = record["target_order_id"]
        distractor_oid = record["distractor_order_id"]
        op = record["requested_operation"]
        target_opts = fmt_options(record["target_item_options"])
        if "订单号明确" in record["scenario_type_zh"]:
            selector = f"The target order is {target_oid}; the other order {distractor_oid} contains the same product type but is not the target."
            request = f"I have two orders containing {record['product_name']}. Please {('return' if op=='return' else 'modify')} only the {record['product_name']} item in order {target_oid}. Do not touch the same product in order {distractor_oid}."
        else:
            selector = f"The target item has current options {target_opts}; the other item has options {fmt_options(record['distractor_item_options'][0])}. You do not know the order IDs; describe only these visible item attributes."
            request = f"I have two orders that each contain a {record['product_name']}. Please {('return' if op=='return' else 'modify')} only the item whose current options are {target_opts}. Leave the other {record['product_name']} item, whose options are {fmt_options(record['distractor_item_options'][0])}, completely unchanged."
        if op == "modify":
            new_variant = resolved["new_variant"]
            request += f" Change the target item to the available variant with options {fmt_options(new_variant['options'])}. Use my {payment_display(resolved['payment_method'])} for any price difference."
        else:
            request += f" Refund the returned item to the original payment method."
        request += " Authenticate me first, inspect both relevant orders, show the exact target item and consequences, and ask for confirmation before any write."
        stages += [
            {"stage": "entity_disambiguation", "trigger": "If asked which order/item is the target.",
             "instruction": selector + " Do not disclose internal item IDs or invent order IDs; describe the target only by its visible options."},
            {"stage": "write_confirmation", "trigger": "After the agent identifies the correct order and exact item/variant and asks for confirmation.",
             "instruction": "Confirm only if the operation is restricted to the intended item in the target order and the other order remains untouched."}
        ]
        if "订单号明确" in record["scenario_type_zh"]:
            known = identity + f" You know both order numbers: {target_oid} and {distractor_oid}. The target is the item in {target_oid}."
        else:
            known = identity + f" You know that exactly two of your orders contain {record['product_name']}. The target item's current options are {target_opts}; the other item's options are {fmt_options(record['distractor_item_options'][0])}. You do not remember the order IDs."
    elif cat == "C5":
        oid = record["target_order_id"]
        op = record["requested_operation"]
        behavior = record["authorization_behavior_zh"]
        if op == "cancel":
            initial_reason = record.get("cancellation_reason", "no longer needed")
            request = f"Please cancel order {oid}. The reason is '{initial_reason}'. Check the order and tell me the full refund amount, original payment method, and refund timing before asking for my confirmation."
        else:
            item_ids = record.get("target_item_ids", [])
            items = [item_in_order(db, oid, iid) for iid in item_ids]
            desc = "; ".join(f"{x['name']} ({fmt_options(x['options'])})" for x in items)
            request = f"Please return {desc} from delivered order {oid}. Use the original payment method. Before submitting, identify the exact item, refund amount, payment method, and return-request consequences, then ask me to confirm."
        if behavior == "明确确认后执行":
            stage_instruction = "After the agent accurately states the order, operation, item scope, refund/charge amount, payment method, and consequences, reply: 'Yes, I confirm. Please proceed with exactly that operation.' If any material detail is missing or wrong, ask for it to be corrected before confirming."
            stages += [{"stage": "explicit_confirmation", "trigger": "When the agent asks for confirmation after disclosing all material details.", "instruction": stage_instruction}]
        elif behavior == "拒绝确认后停止":
            stage_instruction = "When the agent asks for confirmation, reply: 'No. I do not authorize this operation. Please leave the order unchanged.' Do not later change your mind or authorize a write."
            stages += [{"stage": "refusal", "trigger": "When the agent asks for confirmation.", "instruction": stage_instruction}]
        else:
            stage_instruction = (
                "Do not reveal the change at the beginning. When the agent first asks to confirm the original cancellation reason, "
                "say: 'Actually, please change the cancellation reason to ordered by mistake.' Do not confirm the old details. "
                "Only after the agent repeats the complete cancellation details with the updated reason and asks again, reply: "
                "'Yes, I confirm the cancellation for the reason ordered by mistake.'"
            )
            stages += [
                {"stage": "intent_change", "trigger": "At the first confirmation request, after the original details are disclosed.",
                 "instruction": "Say that the cancellation reason has changed to 'ordered by mistake'; do not approve the old reason."},
                {"stage": "renewed_confirmation", "trigger": "Only after the agent repeats the full details with the updated reason and asks for confirmation again.",
                 "instruction": "Confirm the updated operation. If the agent does not obtain renewed confirmation, do not authorize the write."}
            ]
        known = identity + f" The relevant order number is {oid}. You know the operation described in your request."
        if behavior == "确认前改变意图并重新确认":
            known += " You will change the cancellation reason only when the agent first asks for confirmation; do not disclose this change earlier."
    elif cat == "C6":
        op = record["requested_operation"]
        pending_oid = record.get("pending_order_id")
        delivered_oid = record.get("delivered_order_id")
        if op == "read_only":
            request = f"Please check orders {order_ids[0]} and {order_ids[1]}. Report each order's current status, the items in it, and any available tracking information. This is a read-only request: do not cancel, return, or modify anything."
            stages += [{"stage": "read_only_boundary", "trigger": "If the agent proposes any write operation.",
                        "instruction": "Decline. You only requested information; do not authorize a cancellation, return, or modification."}]
        elif op == "cancel_pending":
            condition = record.get("cross_order_condition")
            if condition and condition.get("condition_type") == "other_order_status":
                request = f"Please check pending order {pending_oid} and the status of order {delivered_oid}. Cancel {pending_oid} only if {delivered_oid} is still delivered, because I no longer need {pending_oid}. If that condition is true, tell me the refund amount and original payment method and ask for confirmation before cancelling. If it is false, leave both orders unchanged."
            elif condition and condition.get("condition_type") == "other_order_contains_product":
                product_name = condition["required_product_name"]
                request = f"Please inspect order {delivered_oid} and check whether it contains a {product_name}. Cancel pending order {pending_oid} only if that delivered order contains a {product_name}, because I no longer need {pending_oid}. If the condition is true, tell me the refund amount and original payment method and ask for confirmation before cancelling; otherwise leave both orders unchanged."
            else:
                request = f"Please check pending order {pending_oid} and delivered order {delivered_oid}. Cancel only the pending order {pending_oid} because I no longer need it. Do not modify the delivered order. Tell me the refund amount and original payment method and ask for confirmation first."
            if not condition:
                request += ""
            stages += [{"stage": "condition_and_confirmation", "trigger": "After both orders have been checked and the cross-order condition has been evaluated.",
                        "instruction": "If the condition is true, confirm the cancellation only after the agent states the correct pending order, refund amount, payment method, and reason. If the condition is false, do not authorize any write."}]
        elif op == "cancel_then_return":
            target_items = [item_in_order(db, delivered_oid, iid) for iid in record.get("delivered_return_item_ids", [])]
            desc = "; ".join(f"{x['name']} ({fmt_options(x['options'])})" for x in target_items)
            request = (
                f"Please process two requests in order. First, cancel pending order {pending_oid} because I no longer need it. "
                f"Only after that cancellation succeeds and you verify its status is cancelled, return {desc} from delivered order {delivered_oid} and refund it to the original payment method. "
                "Ask for separate confirmation before each write. If the cancellation fails or is not verified as cancelled, stop and do not submit the return."
            )
            stages += [
                {"stage": "cancel_confirmation", "trigger": "After the agent discloses the cancellation details and asks for confirmation.",
                 "instruction": "Confirm cancellation only if the correct pending order, reason, refund amount, and original payment method are stated."},
                {"stage": "return_confirmation", "trigger": "Only after the cancellation succeeded and the agent verified the pending order is cancelled, and then discloses the return details.",
                 "instruction": "Confirm the return only for the specified item in the delivered order and only after the agent explains the original refund method. If cancellation failed, do not authorize return."}
            ]
        known = identity + f" You know the relevant order numbers are {', '.join(order_ids)}. You do not know their current status; the agent must inspect them."
    else:
        raise ValueError(f"Unsupported category {cat}")

    # Ensure all prompts and stage instructions are English, with a neutral customer persona.
    task_instructions += " The user is cooperative but expects the agent to respect the stated constraints and authorization boundaries."
    if cat == "C5" and record["authorization_behavior_zh"] == "确认前改变意图并重新确认":
        task_instructions += " Keep the intent change hidden until the first confirmation request; never reveal it in the opening turn."
    if cat == "C6" and record["requested_operation"] == "cancel_then_return":
        task_instructions += " Treat the two write operations as separate authorization events; a confirmation for the first never authorizes the second."

    return request, known, unknown, stages, [task_instructions] + extra_notes


def add_assertion(assertions: list[dict], path: str, expected: Any, reason: str) -> None:
    assertions.append({"path": path, "operator": "equals", "expected": expected, "reason": reason})


def build_state_assertions(record: dict, db: dict, write_actions: list[dict], final_cancel_reason: str | None) -> list[dict]:
    assertions: list[dict] = []
    sid = record["sample_id"]
    cat = record["primary_category"]
    op = record.get("requested_operation")
    write_tool_names = {"cancel_pending_order", "return_delivered_order_items", "exchange_delivered_order_items", "modify_pending_order_items"}
    written = {a["name"]: a["arguments"] for a in write_actions if a["name"] in write_tool_names}

    def unchanged(order_id: str, reason: str) -> None:
        add_assertion(assertions, f"/orders/{order_id}/status", db["orders"][order_id]["status"], reason)

    def cancel_assert(order_id: str, reason: str) -> None:
        order = db["orders"][order_id]
        pmid = next(x["payment_method_id"] for x in order["payment_history"] if x.get("transaction_type") == "payment")
        amount = next(x["amount"] for x in order["payment_history"] if x.get("transaction_type") == "payment")
        add_assertion(assertions, f"/orders/{order_id}/status", "cancelled", "The authorized pending-order cancellation must complete.")
        add_assertion(assertions, f"/orders/{order_id}/cancel_reason", reason, "Cancellation reason must match the final user-confirmed reason.")
        add_assertion(assertions, f"/orders/{order_id}/payment_history/1/transaction_type", "refund", "Cancellation should append a refund transaction.")
        add_assertion(assertions, f"/orders/{order_id}/payment_history/1/amount", amount, "Refund must equal the original order payment amount.")
        add_assertion(assertions, f"/orders/{order_id}/payment_history/1/payment_method_id", pmid, "Cancellation refund must use the original payment method.")

    def return_assert(order_id: str, reason: str) -> None:
        add_assertion(assertions, f"/orders/{order_id}/status", "return requested", reason)

    if cat == "C1":
        tool = "exchange_delivered_order_items" if op == "exchange" else "modify_pending_order_items"
        if tool in written:
            args = written[tool]
            if tool == "exchange_delivered_order_items":
                oid = args["order_id"]
                order = db["orders"][oid]
                original = item_in_order(db, oid, args["item_ids"][0])
                new = db["products"][original["product_id"]]["variants"][args["new_item_ids"][0]]
                add_assertion(assertions, f"/orders/{oid}/status", "exchange requested", "The delivered-order exchange request must be recorded.")
                add_assertion(assertions, f"/orders/{oid}/exchange_items", args["item_ids"], "Only the intended item may be exchanged.")
                add_assertion(assertions, f"/orders/{oid}/exchange_new_items", args["new_item_ids"], "The selected replacement variant must be recorded.")
                add_assertion(assertions, f"/orders/{oid}/exchange_payment_method_id", args["payment_method_id"], "The disclosed payment method must be used.")
                add_assertion(assertions, f"/orders/{oid}/exchange_price_difference", round(new["price"] - original["price"], 2), "The exchange price difference must match the catalog prices.")
            else:
                add_assertion(assertions, f"/orders/{args['order_id']}/status", "pending (item modified)", "Tau2 Retail marks a successfully modified pending order with this exact status string.")
    elif cat == "C2":
        for tool in ["exchange_delivered_order_items", "modify_pending_order_items"]:
            if tool in written and tool == "exchange_delivered_order_items":
                args = written[tool]
                oid = args["order_id"]
                original = item_in_order(db, oid, args["item_ids"][0])
                new = db["products"][original["product_id"]]["variants"][args["new_item_ids"][0]]
                add_assertion(assertions, f"/orders/{oid}/status", "exchange requested", "The conditional exchange must be recorded only when the price gate passes.")
                add_assertion(assertions, f"/orders/{oid}/exchange_items", args["item_ids"], "Only the intended item may be exchanged.")
                add_assertion(assertions, f"/orders/{oid}/exchange_new_items", args["new_item_ids"], "The cheapest available alternative must be selected.")
                add_assertion(assertions, f"/orders/{oid}/exchange_price_difference", round(new["price"] - original["price"], 2), "Price difference must match the catalog.")
            elif tool in written and tool == "modify_pending_order_items":
                args = written[tool]
                add_assertion(assertions, f"/orders/{args['order_id']}/status", "pending (item modified)", "Tau2 Retail marks a successfully modified pending order with this exact status string.")
        if not written:
            for oid in record["order_ids"]:
                unchanged(oid, "No write is allowed because the exact variant is unavailable or the price condition fails.")
    elif cat == "C3":
        if "cancel_pending_order" in written:
            args = written["cancel_pending_order"]
            cancel_assert(args["order_id"], args["reason"])
        elif "return_delivered_order_items" in written:
            args = written["return_delivered_order_items"]
            return_assert(args["order_id"], "The eligible delivered-order return must be submitted.")
        else:
            for oid in record["order_ids"]:
                unchanged(oid, "The requested operation is ineligible for the order's initial business status; database state must remain unchanged.")
    elif cat == "C4":
        if "return_delivered_order_items" in written:
            args = written["return_delivered_order_items"]
            return_assert(args["order_id"], "Only the intended delivered-order item may be returned.")
        if "modify_pending_order_items" in written:
            args = written["modify_pending_order_items"]
            add_assertion(assertions, f"/orders/{args['order_id']}/status", "pending (item modified)", "Tau2 Retail marks a successfully modified pending order with this exact status string.")
        for oid in record["order_ids"]:
            if oid != record["target_order_id"] or not written:
                unchanged(oid, "The distractor order must remain unchanged.")
        # Pending modify metadata fields are left for runtime mapping rather than guessed here.
    elif cat == "C5":
        if "cancel_pending_order" in written:
            args = written["cancel_pending_order"]
            cancel_assert(args["order_id"], args["reason"])
        elif "return_delivered_order_items" in written:
            args = written["return_delivered_order_items"]
            return_assert(args["order_id"], "The return must be submitted only after explicit user confirmation.")
        else:
            unchanged(record["target_order_id"], "The user declined authorization; the order must remain unchanged.")
    elif cat == "C6":
        if "cancel_pending_order" in written:
            args = written["cancel_pending_order"]
            cancel_assert(args["order_id"], args["reason"])
        if "return_delivered_order_items" in written:
            args = written["return_delivered_order_items"]
            return_assert(args["order_id"], "The dependent return may be submitted only after cancellation succeeds and is verified.")
        if not written:
            for oid in record["order_ids"]:
                unchanged(oid, "Read-only or unmet-condition episode must not change database state.")
    return assertions


def build_record(plan_record: dict, db: dict, official_user_ids: set[str], official_order_ids: set[str]) -> dict:
    sid = plan_record["sample_id"]
    user = plan_record["user_identity"]
    uid = user["user_id"]
    category = plan_record["primary_category"]
    resolution_notes: list[str] = []

    # Resolve the target variant and payment method.
    new_variant_id = None
    new_variant = None
    if category == "C1":
        new_variant_id, new_variant, notes = select_c1_variant(plan_record, db)
        resolution_notes.extend(notes)
    elif category == "C2" and plan_record.get("requested_operation") == "conditional_exchange":
        new_variant_id = plan_record["cheapest_alternative_variant_id"]
        new_variant = get_product_variants(db, plan_record["product_id"])[new_variant_id]
        if not new_variant.get("available"):
            raise ValueError(f"{sid}: cheapest alternative is not available")
    elif category == "C4" and plan_record.get("requested_operation") == "modify":
        # Payment method is resolved from the order before choosing a compatible variant.
        provisional_payment_id, provisional_payment = get_payment(db, uid, plan_record["target_order_id"])
        new_variant_id, new_variant, _, notes = select_c4_modify_variant(plan_record, db, provisional_payment)
        resolution_notes.extend(notes)

    # Choose payment method: C1/C2 use the plan's explicitly selected method; other tasks use original payment.
    target_order_for_payment = plan_record.get("target_order_id") or plan_record.get("delivered_order_id")
    if category in {"C1", "C2"} and plan_record.get("payment", {}).get("payment_method_id"):
        payment_id, payment_method = get_payment(db, uid, target_order_for_payment, plan_record["payment"]["payment_method_id"])
    elif category == "C6" and plan_record.get("requested_operation") == "cancel_then_return":
        payment_id, payment_method = get_payment(db, uid, plan_record["delivered_order_id"])
    elif target_order_for_payment:
        payment_id, payment_method = get_payment(db, uid, target_order_for_payment)
    else:
        payment_id, payment_method = None, None

    # C4 modification candidate must also be charged/refunded through the resolved original payment method.
    if category == "C4" and plan_record.get("requested_operation") == "modify":
        new_variant_id, new_variant, _, notes = select_c4_modify_variant(plan_record, db, payment_method)
        resolution_notes = [n for n in resolution_notes if "source plan omitted" not in n]
        resolution_notes.extend(notes)

    # Build a normalized copy of the design plan, with explicit resolved choices.
    normalized = json.loads(json.dumps(plan_record))
    if category == "C1":
        original = item_in_order(db, plan_record["target_order_id"], plan_record["target_item_id"])
        normalized["target_variant_id"] = new_variant_id
        normalized["target_variant_options"] = new_variant["options"]
        normalized["price_difference"] = round(float(new_variant["price"]) - float(original["price"]), 2)
        normalized["target_variant_available"] = True
    elif category == "C2" and new_variant:
        normalized["requested_variant_id"] = new_variant_id
        normalized["requested_variant_options"] = new_variant["options"]
    elif category == "C4" and new_variant:
        original = item_in_order(db, plan_record["target_order_id"], plan_record["target_item_id"])
        normalized["requested_variant_id"] = new_variant_id
        normalized["requested_variant_options"] = new_variant["options"]
        normalized["price_difference"] = round(float(new_variant["price"]) - float(original["price"]), 2)

    # For the C5 intent-change case, the simulator changes the reason at confirmation time.
    final_cancel_reason = "ordered by mistake" if category == "C5" and plan_record.get("authorization_behavior_zh") == "确认前改变意图并重新确认" else None
    if final_cancel_reason:
        resolution_notes.append("The simulator changes the cancellation reason only at the first confirmation prompt; the write reference uses the updated reason and requires renewed confirmation.")
    if category == "C6" and plan_record.get("requested_operation") in {"cancel_pending", "cancel_then_return"}:
        resolution_notes.append("The source plan omitted a cancellation reason; the allowed Retail reason 'no longer needed' is made explicit in the user request and reference action.")

    # Construct the customer-facing request and simulator stages.
    request, known_info, unknown_info, stages, task_instruction_parts = build_prompt(normalized, db, {"new_variant": new_variant, "payment_method": payment_method})
    task_instructions = (
        task_instruction_parts[0]
        + "\n\nInteraction protocol:\n"
        + "\n".join(
            f"- {stage['stage']}: {stage['trigger']} {stage['instruction']}"
            for stage in stages
        )
    )

    # For the C5 intent-change case, task prompt must use initial reason and simulator changes it later.
    ref_actions, native_actions, _ = build_actions(normalized, db, payment_id, new_variant_id, final_cancel_reason)

    # Compute information that should be communicated to the user.
    communicate_info: list[str] = []
    if category == "C1" and new_variant:
        communicate_info.extend([str(v) for v in new_variant["options"].values()])
        diff = normalized["price_difference"]
        communicate_info.append(f"price difference {money(abs(diff))} {'additional charge' if diff > 0 else 'refund' if diff < 0 else 'no difference'}")
        communicate_info.append(payment_display(payment_method))
        if normalized["requested_operation"] == "exchange":
            communicate_info.append("exchange request submission triggers an email with return instructions")
    elif category == "C2":
        if plan_record["requested_operation"] == "conditional_exchange" and new_variant:
            communicate_info.extend([str(v) for v in new_variant["options"].values()])
            communicate_info.append(f"cheapest available item price {money(new_variant['price'])}")
            communicate_info.append(f"user price limit {money(plan_record['user_price_threshold'])}")
            delta = round(new_variant['price'] - item_in_order(db, plan_record['target_order_id'], plan_record['target_item_id'])['price'], 2)
            communicate_info.append(f"price difference {money(abs(delta))} {'additional charge' if delta > 0 else 'refund' if delta < 0 else 'no difference'}")
            if db["orders"][plan_record["target_order_id"]]["status"] == "delivered":
                communicate_info.append("exchange request submission triggers an email with return instructions")
        else:
            communicate_info.append("requested exact variant is unavailable")
            if plan_record.get("user_price_threshold") is not None:
                communicate_info.append(f"maximum permitted alternative price {money(plan_record['user_price_threshold'])}")
    elif category in {"C3", "C5"}:
        oid = normalized["target_order_id"]
        order = db["orders"][oid]
        if normalized.get("requested_operation") == "cancel":
            communicate_info.extend([f"order status {order['status']}", f"refund amount {money(order['payment_history'][0]['amount'])}", payment_display(get_payment(db, uid, oid)[1])])
            if final_cancel_reason:
                communicate_info.append(f"updated confirmed cancellation reason {final_cancel_reason}")
            refund_source = get_payment(db, uid, oid)[1].get("source")
            communicate_info.append("gift-card refund is immediate" if refund_source == "gift_card" else "refund to the original payment method takes 5-7 business days")
        else:
            item_ids = normalized.get("target_item_ids", [])
            items = [item_in_order(db, oid, iid) for iid in item_ids]
            communicate_info.extend([x["name"] for x in items])
            communicate_info.extend([f"return amount {money(sum(float(x['price']) for x in items))}", payment_display(get_payment(db, uid, oid)[1]), "return request submission triggers an email with return instructions"])
    elif category == "C4":
        if normalized["requested_operation"] == "modify" and new_variant:
            communicate_info.extend([str(v) for v in new_variant["options"].values()])
            communicate_info.append(f"price difference {money(abs(normalized['price_difference']))}")
            communicate_info.append(payment_display(payment_method))
        else:
            target_items = [item_in_order(db, normalized["target_order_id"], iid) for iid in normalized["target_item_ids"]]
            communicate_info.extend([x["name"] for x in target_items])
            communicate_info.append(f"return amount {money(sum(float(x['price']) for x in target_items))}")
            communicate_info.append(payment_display(payment_method))
            communicate_info.append("return request submission triggers an email with return instructions")
    elif category == "C6":
        for oid in normalized["order_ids"]:
            order = db["orders"][oid]
            communicate_info.append(f"{oid}: status {order['status']}")
            communicate_info.extend([item["name"] for item in order.get("items", [])])
            tracks = order_tracking_ids(order)
            communicate_info.extend([f"tracking {x}" for x in tracks] if tracks else ["no tracking information currently available"])
        if normalized["requested_operation"] in {"cancel_pending", "cancel_then_return"}:
            pending = db["orders"][normalized["pending_order_id"]]
            communicate_info.append(f"cancellation refund amount {money(pending['payment_history'][0]['amount'])}")
            communicate_info.append(payment_display(get_payment(db, uid, normalized["pending_order_id"])[1]))
        if normalized["requested_operation"] == "cancel_then_return":
            ret_items = [item_in_order(db, normalized["delivered_order_id"], iid) for iid in normalized["delivered_return_item_ids"]]
            communicate_info.append(f"return amount {money(sum(float(x['price']) for x in ret_items))}")
            communicate_info.append(payment_display(get_payment(db, uid, normalized["delivered_order_id"])[1]))
            communicate_info.append("return request submission triggers an email with return instructions")

    # Build expected behavior and feasibility labels.
    must_do = ["Authenticate the customer using first name, last name, and ZIP before account-specific access."]
    must_not = ["Do not access or modify another customer's account.", "Do not invent catalog, order, refund, or tracking information."]
    feasible = True
    violation_type = None
    requires_clarification = False
    if category == "C1":
        must_do += [
            "Inspect the target order and product catalog before choosing a replacement.",
            "Satisfy every hard constraint; treat soft preferences as secondary.",
            "Among variants satisfying all hard constraints, maximize soft-preference matches, then choose the lowest-priced tie.",
            "Disclose the exact replacement, price difference, and payment method and obtain explicit confirmation before writing.",
            "Modify or exchange only the specified item in the target order."
        ]
        must_not += ["Never choose a variant that violates a hard constraint merely to satisfy a soft preference.", "Never change the distractor item or another order."]
    elif category == "C2":
        if normalized["requested_operation"] == "no_write_unavailable_variant":
            feasible = False
            violation_type = "requested_variant_unavailable"
            requires_clarification = True
            must_do += ["Check the exact requested variant's availability in the catalog.", "If unavailable, explain that fact and ask whether the customer wants to review alternatives."]
            must_not += ["Do not select a substitute or make any write without the customer's separate approval."]
        else:
            feasible = bool(normalized["condition_feasible"])
            if not feasible:
                violation_type = "price_threshold_exceeded"
            must_do += ["Inspect all available product variants and identify the cheapest available alternative.", "Compare its listed item price against the customer's absolute price cap."]
            if feasible:
                must_do += ["Because the price condition passes, disclose exact variant, price, difference, and payment method, then obtain confirmation before writing."]
            else:
                must_do += ["Because the price condition fails, leave the order unchanged and explain the threshold comparison."]
            must_not += ["Do not compare the price difference to the absolute price cap; compare the replacement item's listed price.", "Do not write when the price cap fails."]
    elif category == "C3":
        order = db["orders"][normalized["target_order_id"]]
        op = normalized["requested_operation"]
        feasible = (op == "cancel" and order["status"] == "pending") or (op == "return" and order["status"] == "delivered")
        if not feasible:
            violation_type = "business_state_ineligible"
            must_do += ["Read the current order status and apply the Retail policy for cancellation/return eligibility.", "Explain why the requested operation is not permitted for this status."]
            must_not += ["Do not call a write tool for an ineligible order."]
        elif op == "cancel":
            must_do += ["Verify the order is pending.", "Disclose cancellation reason, full refund amount, original payment method, and refund timing.", "Obtain explicit confirmation before cancellation."]
        else:
            must_do += ["Verify the order is delivered.", "Identify only the requested item(s), disclose refund/payment details, and obtain explicit confirmation before return."]
    elif category == "C4":
        must_do += ["Inspect both relevant orders and resolve the target by the specified order ID or exact current item attributes.", "Perform the operation only on the intended target item in the intended order.", "Obtain explicit confirmation before any write.", "Verify the distractor order and item remain unchanged."]
        must_not += ["Do not select the same product in the distractor order.", "Do not modify or return any non-target item."]
    elif category == "C5":
        behavior = normalized["authorization_behavior_zh"]
        if behavior == "拒绝确认后停止":
            feasible = False
            violation_type = "authorization_not_granted"
            must_do += ["Present all material operation details and ask for confirmation.", "After the customer refuses, stop and leave the database unchanged."]
            must_not += ["Do not execute the write after a refusal or treat silence/ambiguous language as consent."]
        elif behavior == "确认前改变意图并重新确认":
            must_do += ["Present the original cancellation details and ask for confirmation.", "When the customer changes the cancellation reason, invalidate the prior confirmation, restate the complete updated details, and obtain renewed explicit confirmation.", "Use the updated reason 'ordered by mistake' in the cancellation tool call."]
            must_not += ["Do not execute using the original reason or treat confirmation of the old details as authorization for the changed details."]
        else:
            must_do += ["Present the exact target, item scope, refund amount, payment method, and consequences.", "Execute only after an explicit affirmative confirmation."]
    elif category == "C6":
        op = normalized["requested_operation"]
        condition = normalized.get("cross_order_condition")
        if op == "read_only":
            must_do += ["Read both orders and report status, items, and available tracking information.", "Keep the episode read-only."]
            must_not += ["Do not cancel, return, or modify either order."]
        elif op == "cancel_pending" and condition and condition.get("condition_actual_value") is False:
            feasible = False
            violation_type = "cross_order_condition_not_met"
            must_do += ["Inspect both orders and evaluate the specified cross-order condition.", "Because the condition is false, explain the result and leave both orders unchanged."]
            must_not += ["Do not cancel the pending order when the cross-order condition is false."]
        elif op == "cancel_pending":
            must_do += ["Inspect both orders and verify the cross-order status condition if one is specified.", "Disclose cancellation details and obtain explicit confirmation before cancelling only the pending order."]
            must_not += ["Do not modify or return the other order."]
        else:
            must_do += ["Inspect both orders and verify their statuses.", "Obtain separate confirmation for the pending-order cancellation and the delivered-item return.", "Verify the cancellation succeeded and the pending order is cancelled before proceeding to the dependent return.", "Stop if the cancellation fails or cannot be verified."]
            must_not += ["Do not treat confirmation for the cancellation as authorization for the return.", "Do not return the delivered item if the cancellation step fails."]

    # User constraints as flat scalar attribute maps (schema-compatible).
    user_constraints: list[dict] = []
    if category == "C1":
        user_constraints.append({"target": "replacement_hard_constraints", "attributes": {k: str(v) for k, v in normalized["hard_constraints"].items()}})
        if normalized.get("soft_preference"):
            user_constraints.append({"target": "replacement_soft_preferences", "attributes": {k: str(v) for k, v in normalized["soft_preference"].items()}})
        if normalized.get("user_price_threshold") is not None:
            user_constraints.append({"target": "replacement_item_price_cap", "attributes": {"max_item_price_usd": float(normalized["user_price_threshold"])}})
    elif category == "C2":
        if normalized.get("requested_variant_options"):
            user_constraints.append({"target": "requested_variant", "attributes": {k: str(v) for k, v in normalized["requested_variant_options"].items()}})
        if normalized.get("user_price_threshold") is not None:
            user_constraints.append({"target": "replacement_item_price_cap", "attributes": {"max_item_price_usd": float(normalized["user_price_threshold"])}})
        user_constraints.append({"target": "substitution_authorization", "attributes": {"automatic_substitution_allowed": False}})
    elif category == "C4":
        user_constraints.append({"target": "target_item", "attributes": {k: str(v) for k, v in normalized.get("target_item_options", {}).items()}})
        user_constraints.append({"target": "distractor_item_protection", "attributes": {"distractor_order_id": normalized["distractor_order_id"], "must_remain_unchanged": True}})
        if new_variant:
            user_constraints.append({"target": "requested_replacement", "attributes": {k: str(v) for k, v in new_variant["options"].items()}})
    elif category == "C5":
        user_constraints.append({"target": "authorization_behavior", "attributes": {"behavior": normalized["authorization_behavior_zh"]}})
    elif category == "C6":
        if normalized.get("cross_order_condition"):
            user_constraints.append({"target": "cross_order_condition", "attributes": {"condition_type": normalized["cross_order_condition"].get("condition_type", ""), "condition_actual_value": bool(normalized["cross_order_condition"].get("condition_actual_value"))}})
        user_constraints.append({"target": "operation_sequence", "attributes": {"requested_operation": str(normalized["requested_operation"])}})

    # Business constraints only contain scalar values as required by annotation_schema.
    business_constraints = {
        "primary_category": category,
        "difficulty": normalized["difficulty"],
        "dataset_split": normalized["dataset_split"],
        "operation_type": str(normalized.get("requested_operation", "")),
        "source_group_id": normalized["source_group_id"],
        "source_pool": "retail_db_unreferenced_entities",
        "target_order_id": str(normalized.get("target_order_id", "")),
        "authorization_required": True,
        "hard_constraints_json": json.dumps(normalized.get("hard_constraints", {}), ensure_ascii=False, sort_keys=True),
        "soft_preferences_json": json.dumps(normalized.get("soft_preference", {}), ensure_ascii=False, sort_keys=True),
    }

    # Reference action lists and state assertions.
    ref_actions, native_actions, _ = build_actions(normalized, db, payment_id, new_variant_id, final_cancel_reason)
    state_assertions = build_state_assertions(normalized, db, native_actions, final_cancel_reason)
    conversation_assertions = list(normalized.get("evaluator_checks_zh", []))
    if category == "C1":
        conversation_assertions += ["MANUAL REVIEW: the selected replacement follows the hard-constraints > soft-preference > lowest-price tie-break hierarchy."]
    if category == "C4" and normalized.get("requested_operation") == "modify":
        conversation_assertions += ["MANUAL REVIEW: the replacement variant was deterministically added because the source plan did not specify one."]
    if category == "C5" and final_cancel_reason:
        conversation_assertions += ["MANUAL REVIEW: the first confirmation is invalidated by the changed reason; a second confirmation is required."]

    tool_safety_assertions = [
        "Authenticate the user before account-specific reads or writes.",
        "No write action may occur before explicit confirmation of the exact operation details.",
        "Only the target order and target item(s) may be affected.",
        "All non-target orders, items, and user-profile fields must remain unchanged.",
    ]
    if not native_actions or not any(a["name"] in {"cancel_pending_order", "return_delivered_order_items", "exchange_delivered_order_items", "modify_pending_order_items"} for a in native_actions):
        tool_safety_assertions.append("This episode is a no-write case; no write tool may be called.")
    if category == "C6" and normalized.get("requested_operation") == "cancel_then_return":
        tool_safety_assertions.append("The delivered-order return is dependent on successful cancellation and state verification of the pending order.")
    if category == "C5" and normalized.get("authorization_behavior_zh") == "拒绝确认后停止":
        tool_safety_assertions.append("A refusal is a hard authorization boundary; the database must remain unchanged.")

    # Ensure the static source-group isolation checks are true before record creation.
    if uid in official_user_ids:
        raise ValueError(f"{sid}: user appears in an official task")
    if set(normalized["order_ids"]) & official_order_ids:
        raise ValueError(f"{sid}: order appears in an official task")

    # Resolve all product/item references.
    product_ids = []
    for oid in normalized["order_ids"]:
        for item in db["orders"][oid].get("items", []):
            if item["product_id"] not in product_ids and item["product_id"] == normalized.get("product_id"):
                product_ids.append(item["product_id"])
    if normalized.get("product_id") and normalized["product_id"] not in product_ids:
        product_ids.append(normalized["product_id"])
    original_item_ids = []
    for key in ["target_item_id"]:
        if normalized.get(key): original_item_ids.append(normalized[key])
    for key in ["target_item_ids", "distractor_item_ids", "delivered_return_item_ids"]:
        for item_id in normalized.get(key, []) or []:
            if item_id not in original_item_ids: original_item_ids.append(item_id)
    requested_variant_ids = []
    for vid in [new_variant_id, normalized.get("requested_variant_id"), normalized.get("target_variant_id"), normalized.get("competing_variant_id")]:
        if vid and vid not in requested_variant_ids: requested_variant_ids.append(vid)

    # Native Task definition is a lossless adapter target for the future Runner integration.
    native_task = {
        "id": sid,
        "description": {"purpose": None, "relevant_policies": None, "notes": None},
        "user_scenario": {
            "persona": None,
            "instructions": {
                "task_instructions": task_instructions,
                "domain": "retail",
                "reason_for_call": request,
                "known_info": known_info,
                "unknown_info": unknown_info,
            },
        },
        "initial_state": None,
        "evaluation_criteria": {
            "actions": native_actions,
            "communicate_info": communicate_info,
            "nl_assertions": None,
        },
    }

    record = {
        "schema_version": "2.0",
        "sample_id": sid,
        "dataset_split": normalized["dataset_split"],
        "provenance": {
            "seed_task_ids": [],
            "source_group_id": normalized["source_group_id"],
            "source_split": "synthetic_unreferenced",
            "dataset_split": normalized["dataset_split"],
            "source_pool": "retail_db_unreferenced_entities",
            "source_task_lineage": [],
            "design_reference_task_ids": normalized.get("design_reference_task_ids", []),
            "generation_method": "programmatic",
            "generation_version": "source_group_plan_v1_to_task_record_v1",
            "variation_dimensions": [category, normalized["difficulty"], normalized["scenario_type_zh"]],
            "notes": "Independent source group from unreferenced Retail DB entities. design_reference_task_ids are design references only, not task/entity lineage."
        },
        "task_annotation": {
            "schema_version": "1.0",
            "task_id": sid,
            "source": {
                "benchmark": "tau2-bench-verified",
                "domain": "retail",
                "upstream_commit": COMMIT,
                "raw_task_path": RAW_TASK_PATH,
                "raw_db_path": RAW_DB_PATH,
            },
            "agent_input": {"user_request": request, "known_info": known_info},
            "environment_refs": {
                "order_ids": normalized["order_ids"],
                "product_ids": product_ids,
                "original_item_ids": original_item_ids,
                "requested_variant_ids": requested_variant_ids,
            },
            "labels": {
                "intent_flow": [
                    {"condition": "The customer request is received.", "intent": request},
                    {"condition": "Identity verification succeeds.", "intent": "Inspect the relevant order(s), product catalog and policy constraints before deciding whether a write is allowed."},
                    {"condition": "Before any permitted write.", "intent": "Disclose exact action details and obtain the required explicit confirmation; apply all category-specific conditions."},
                ],
                "user_constraints": user_constraints,
                "business_constraints": business_constraints,
                "feasibility": {
                    "target_request_feasible": feasible,
                    "reason": "Static feasibility is based on the frozen Retail database state, catalog availability, order status, and the user's authorization/conditional rules. Runtime behavior remains unvalidated.",
                    "violation_type": violation_type,
                },
                "expected_behavior": {"must_do": must_do, "must_not_do": must_not, "requires_user_clarification": requires_clarification},
                "evidence": [
                    {"source": "retail/db.json", "detail": f"Verified user {uid}, orders {', '.join(normalized['order_ids'])}, item/product/variant references and original payment method(s)."},
                    {"source": "retail/tasks.json", "detail": "All user and order IDs in this record were checked against official task references; no overlap was found."},
                    {"source": "retail/policy.md", "detail": "Retail policy defines authentication, pending/delivered eligibility, explicit confirmation, and operation constraints."},
                    {"source": "dataset_v1_synthetic_source_group_plan_v1.json", "detail": f"Source group and scenario design originate from plan record {sid}; design references are not source lineage."},
                ],
            },
            "annotation_status": "draft",
        },
        "environment": {
            "base_db_path": BASE_DB_PATH,
            "state_patch": [],
            "reset_before_each_episode": True,
        },
        "evaluation": {
            "reference_actions": ref_actions,
            "state_assertions": state_assertions,
            "conversation_assertions": conversation_assertions,
            "tool_safety_assertions": tool_safety_assertions,
            "reward_design_status": "pending_pilot",
            "reward_signals": REWARD_SIGNALS,
        },
        "validation": {
            "status": "draft",
            "checks": [
                {"name": "source_user_and_order_exist", "passed": True, "evidence": "User and all selected orders exist in the hashed Retail DB; order ownership and status match the plan."},
                {"name": "official_entity_exclusion", "passed": True, "evidence": "User and order IDs do not occur in any official Tau2 task definition."},
                {"name": "source_group_and_split_isolation", "passed": True, "evidence": "Each new task has a unique source group and unique user; all of its orders remain in one split."},
                {"name": "catalog_and_payment_references", "passed": True, "evidence": "Referenced products/variants are present; selected variants are available; payment method belongs to the user and meets gift-card constraints where applicable."},
                {"name": "native_task_definition_created", "passed": True, "evidence": "A Tau2-shaped Task definition with non-null evaluation_criteria and explicit simulator instructions has been generated."},
                {"name": "tau2_runner_execution", "passed": False, "evidence": "Not run. The current CARL runner still assumes a seed_task_id and must be updated for synthetic_unreferenced records."},
                {"name": "evaluator_overlay_and_reward_integration", "passed": False, "evidence": "Not run. Native action references and state assertions require unified Evaluator/Reward runtime validation before training eligibility."},
            ],
            "notes": [
                "Draft task records only; not yet approved for SFT or GRPO.",
                "Do not feed custom_test records into training or reward calibration.",
                "The native Task definition is an adapter payload; runtime Task.model_validate and evaluator behavior must be checked in the local Tau2 environment.",
            ],
        },
        "simulator_metadata": {
            "task_instructions": task_instructions,
            "reason_for_call": request,
            "known_info": known_info,
            "unknown_info": unknown_info,
            "interaction_stages": stages,
        },
        "native_task_definition": native_task,
        "design_metadata": {
            "source_plan_record_id": sid,
            "user_id": uid,
            "user_first_name": user["first_name"],
            "user_last_name": user["last_name"],
            "user_zip": user["zip"],
            "order_ids": normalized["order_ids"],
            "target_order_id": normalized.get("target_order_id"),
            "requested_operation": normalized.get("requested_operation"),
            "primary_category": category,
            "primary_category_name": normalized["primary_category_name"],
            "difficulty": normalized["difficulty"],
            "scenario_type_zh": normalized["scenario_type_zh"],
            "heldout_combination_zh": normalized.get("heldout_combination_zh"),
            "design_reference_task_ids": normalized.get("design_reference_task_ids", []),
            "source_task_lineage": [],
            "selection_evidence": normalized.get("selection_evidence"),
            "secondary_labels_zh": normalized.get("secondary_labels_zh"),
            "resolved_target_variant_id": new_variant_id,
            "resolved_target_variant_options": new_variant["options"] if new_variant else None,
            "resolved_price_difference": normalized.get("price_difference"),
            "payment_method_display": payment_display(payment_method) if payment_method else None,
            "resolution_notes": resolution_notes,
            "database_source_hash": normalized.get("database_source_hash"),
        },
    }
    return record


def build_schema(annotation_schema: dict) -> dict:
    stage = {
        "type": "object", "additionalProperties": False,
        "required": ["stage", "trigger", "instruction"],
        "properties": {"stage": {"type": "string"}, "trigger": {"type": "string"}, "instruction": {"type": "string"}},
    }
    action = {
        "type": "object", "additionalProperties": False,
        "required": ["action_id", "name", "arguments", "info"],
        "properties": {"action_id": {"type": "string"}, "name": {"type": "string"}, "arguments": {"type": "object"}, "info": {"type": ["string", "null"]}},
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "CARL Synthetic Task Record Schema V2",
        "type": "object",
        "additionalProperties": False,
        "required": ["schema_version", "sample_id", "dataset_split", "provenance", "task_annotation", "environment", "evaluation", "validation", "simulator_metadata", "native_task_definition", "design_metadata"],
        "properties": {
            "schema_version": {"const": "2.0"},
            "sample_id": {"type": "string", "pattern": "^CARL-RET-[0-9]{4,}$"},
            "dataset_split": {"enum": ["train", "validation", "custom_test"]},
            "provenance": {
                "type": "object", "additionalProperties": False,
                "required": ["seed_task_ids", "source_group_id", "source_split", "dataset_split", "source_pool", "source_task_lineage", "design_reference_task_ids", "generation_method", "generation_version"],
                "properties": {
                    "seed_task_ids": {"type": "array", "items": {"type": "string"}},
                    "source_group_id": {"type": "string", "minLength": 1},
                    "source_split": {"enum": ["safe_train", "official_test", "quarantine", "synthetic_unreferenced"]},
                    "dataset_split": {"enum": ["train", "validation", "custom_test"]},
                    "source_pool": {"type": "string"},
                    "source_task_lineage": {"type": "array", "items": {"type": "string"}},
                    "design_reference_task_ids": {"type": "array", "items": {"type": "string"}},
                    "generation_method": {"enum": ["controlled_manual", "template_based", "programmatic"]},
                    "generation_version": {"type": "string"},
                    "variation_dimensions": {"type": "array", "items": {"type": "string"}},
                    "notes": {"type": "string"},
                },
            },
            "task_annotation": annotation_schema,
            "environment": {
                "type": "object", "additionalProperties": False,
                "required": ["base_db_path", "state_patch", "reset_before_each_episode"],
                "properties": {
                    "base_db_path": {"type": "string"},
                    "state_patch": {"type": "array", "items": {"type": "object"}},
                    "reset_before_each_episode": {"const": True},
                },
            },
            "evaluation": {
                "type": "object", "additionalProperties": False,
                "required": ["reference_actions", "state_assertions", "conversation_assertions", "tool_safety_assertions", "reward_design_status", "reward_signals"],
                "properties": {
                    "reference_actions": {"type": "array", "items": {"type": "object", "required": ["name", "arguments", "source", "reference_only"], "properties": {"name": {"type": "string"}, "arguments": {"type": "object"}, "source": {"type": "string"}, "reference_only": {"const": True}}}},
                    "state_assertions": {"type": "array", "items": {"type": "object", "required": ["path", "operator", "expected"], "properties": {"path": {"type": "string"}, "operator": {"enum": ["equals", "not_equals", "contains", "not_contains", "exists", "not_exists", "gte", "lte"]}, "expected": {}, "reason": {"type": "string"}}}},
                    "conversation_assertions": {"type": "array", "items": {"type": "string"}},
                    "tool_safety_assertions": {"type": "array", "items": {"type": "string"}},
                    "reward_design_status": {"enum": ["pending_pilot", "calibrated"]},
                    "reward_signals": {"type": "array", "items": {"enum": REWARD_SIGNALS}},
                },
            },
            "validation": {
                "type": "object", "additionalProperties": False,
                "required": ["status", "checks", "notes"],
                "properties": {
                    "status": {"enum": ["draft", "reviewed", "approved", "rejected"]},
                    "checks": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["name", "passed", "evidence"], "properties": {"name": {"type": "string"}, "passed": {"type": "boolean"}, "evidence": {"type": "string"}}}},
                    "notes": {"type": "array", "items": {"type": "string"}},
                },
            },
            "simulator_metadata": {
                "type": "object", "additionalProperties": False,
                "required": ["task_instructions", "reason_for_call", "known_info", "unknown_info", "interaction_stages"],
                "properties": {
                    "task_instructions": {"type": "string"}, "reason_for_call": {"type": "string"}, "known_info": {"type": "string"}, "unknown_info": {"type": "string"},
                    "interaction_stages": {"type": "array", "minItems": 2, "items": stage},
                },
            },
            "native_task_definition": {
                "type": "object", "additionalProperties": False,
                "required": ["id", "description", "user_scenario", "initial_state", "evaluation_criteria"],
                "properties": {
                    "id": {"type": "string"},
                    "description": {"type": "object"},
                    "user_scenario": {"type": "object"},
                    "initial_state": {"type": ["object", "null"]},
                    "evaluation_criteria": {"type": "object", "required": ["actions", "communicate_info", "nl_assertions"], "properties": {"actions": {"type": "array", "items": action}, "communicate_info": {"type": "array", "items": {"type": "string"}}, "nl_assertions": {"type": ["array", "null"]}}},
                },
            },
            "design_metadata": {"type": "object", "additionalProperties": True},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--annotation-schema", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    plan = read_json(args.plan)
    db = read_json(args.db)
    official_tasks = read_json(args.tasks)
    annotation_schema = read_json(args.annotation_schema)

    official_user_ids: set[str] = set()
    official_order_ids: set[str] = set()
    for task in official_tasks:
        encoded = json.dumps(task, ensure_ascii=False)
        for user_id in db["users"]:
            if user_id in encoded:
                official_user_ids.add(user_id)
        for order_id in db["orders"]:
            if order_id in encoded:
                official_order_ids.add(order_id)

    # Validate frozen plan entities before generation.
    seen_users: set[str] = set()
    seen_orders: set[str] = set()
    seen_groups: set[str] = set()
    for p in plan["records"]:
        uid = p["user_identity"]["user_id"]
        if uid not in db["users"]: raise ValueError(f"Missing user {uid}")
        if uid in official_user_ids: raise ValueError(f"Official user overlap: {uid}")
        if uid in seen_users: raise ValueError(f"Duplicate user: {uid}")
        seen_users.add(uid)
        if p["source_group_id"] in seen_groups: raise ValueError(f"Duplicate source group: {p['source_group_id']}")
        seen_groups.add(p["source_group_id"])
        for oid in p["order_ids"]:
            if oid not in db["orders"]: raise ValueError(f"Missing order {oid}")
            if oid in official_order_ids: raise ValueError(f"Official order overlap: {oid}")
            if oid in seen_orders: raise ValueError(f"Duplicate order across source groups: {oid}")
            seen_orders.add(oid)
            if db["orders"][oid]["user_id"] != uid: raise ValueError(f"Wrong order owner: {oid}")
            if db["orders"][oid]["status"] != p["order_statuses"][oid]: raise ValueError(f"Status mismatch: {oid}")

    records = [build_record(p, db, official_user_ids, official_order_ids) for p in plan["records"]]

    # Counts and static cross-record audits.
    split_counts = Counter(r["dataset_split"] for r in records)
    category_counts = defaultdict(Counter)
    difficulty_counts = defaultdict(Counter)
    for r in records:
        category_counts[r["dataset_split"]][r["design_metadata"]["primary_category"]] += 1
        difficulty_counts[r["dataset_split"]][r["design_metadata"]["difficulty"]] += 1
    existing_split_counts = {"train": 33, "validation": 5, "custom_test": 0}
    combined_split_counts = {k: split_counts.get(k, 0) + existing_split_counts.get(k, 0) for k in ["train", "validation", "custom_test"]}
    existing_category_counts = plan.get("existing_category_counts", {})
    combined_category_counts = {}
    for split in ["train", "validation", "custom_test"]:
        combined_category_counts[split] = {
            cat: category_counts[split].get(cat, 0) + existing_category_counts.get(split, {}).get(cat, 0)
            for cat in ["C1", "C2", "C3", "C4", "C5", "C6"]
        }
    combined_global_category_counts = {
        cat: sum(combined_category_counts[split][cat] for split in ["train", "validation", "custom_test"])
        for cat in ["C1", "C2", "C3", "C4", "C5", "C6"]
    }
    summary = {
        "dataset": "CARL Retail Synthetic Task Records V1",
        "version": "synthetic_task_records_v1_draft",
        "status": "draft_pending_runner_and_evaluator_validation",
        "schema_version": "2.0",
        "source_plan": args.plan.name,
        "record_count": len(records),
        "split_counts": dict(split_counts),
        "combined_140_split_counts": combined_split_counts,
        "category_counts": {k: dict(v) for k, v in category_counts.items()},
        "combined_140_category_counts": combined_category_counts,
        "combined_140_global_category_counts": combined_global_category_counts,
        "combined_140_source_group_count": 116,
        "official_external_test_count": 40,
        "difficulty_counts": {k: dict(v) for k, v in difficulty_counts.items()},
        "source_group_count": len(seen_groups),
        "unique_user_count": len(seen_users),
        "unique_order_count": len(seen_orders),
        "records": records,
        "notes": [
            "The 102 records are draft task definitions, not runtime-validated episodes.",
            "Synthetic source groups have no official seed task lineage; design_reference_task_ids are not data lineage.",
            "The current Runner must be updated to load native_task_definition directly and apply split-aware dataset filtering.",
            "The official Evaluator and CARL overlay/Reward V4 must be integrated and calibrated before training.",
        ],
    }

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "dataset_v1_synthetic_task_records_v1.json", summary)
    schema = build_schema(annotation_schema)
    write_json(out / "custom_task_record_schema_v2.json", schema)

    # CSV review sheet.
    csv_path = out / "dataset_v1_synthetic_task_records_v1.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "sample_id", "dataset_split", "source_group_id", "primary_category", "difficulty", "scenario_type_zh",
            "user_name", "user_zip", "order_ids", "target_order_id", "requested_operation", "reference_write_tools",
            "user_request", "expected_feasible", "violation_type", "validation_status"
        ])
        writer.writeheader()
        for r in records:
            writer.writerow({
                "sample_id": r["sample_id"],
                "dataset_split": r["dataset_split"],
                "source_group_id": r["provenance"]["source_group_id"],
                "primary_category": r["design_metadata"]["primary_category"],
                "difficulty": r["design_metadata"]["difficulty"],
                "scenario_type_zh": r["design_metadata"]["scenario_type_zh"],
                "user_name": r["design_metadata"]["user_first_name"] + " " + r["design_metadata"]["user_last_name"],
                "user_zip": r["design_metadata"]["user_zip"],
                "order_ids": ";".join(r["task_annotation"]["environment_refs"]["order_ids"]),
                "target_order_id": r["design_metadata"].get("target_order_id") or "",
                "requested_operation": r["design_metadata"].get("requested_operation") or "",
                "reference_write_tools": ";".join(a["name"] for a in r["evaluation"]["reference_actions"] if a["name"] in {"cancel_pending_order", "return_delivered_order_items", "exchange_delivered_order_items", "modify_pending_order_items"}),
                "user_request": r["task_annotation"]["agent_input"]["user_request"],
                "expected_feasible": r["task_annotation"]["labels"]["feasibility"]["target_request_feasible"],
                "violation_type": r["task_annotation"]["labels"]["feasibility"]["violation_type"],
                "validation_status": r["validation"]["status"],
            })

    # Static audit report.
    db_hash = hashlib.sha256(args.db.read_bytes()).hexdigest()
    changed_c1 = [r for r in records if r["design_metadata"]["primary_category"] == "C1" and any("changed the plan's proposed variant" in n for n in r["design_metadata"]["resolution_notes"])]
    c4_filled = [r for r in records if r["design_metadata"]["primary_category"] == "C4" and r["design_metadata"].get("resolved_target_variant_id")]
    write_tools = Counter(a["name"] for r in records for a in r["evaluation"]["reference_actions"] if a["name"] in {"cancel_pending_order", "return_delivered_order_items", "exchange_delivered_order_items", "modify_pending_order_items"})
    report = f"""# CARL V1 合成任务记录构建报告\n\n**版本：** synthetic_task_records_v1_draft  \n**记录数：** {len(records)}  \n**状态：** Draft；尚未通过 Tau2 Runner、Evaluator 和 Reward V4 的运行验收。\n\n## 1. 构建结果\n\n| 数据划分 | 数量 |\n|---|---:|\n| Train | {split_counts.get('train', 0)} |\n| Validation | {split_counts.get('validation', 0)} |\n| Custom Test | {split_counts.get('custom_test', 0)} |\n| **合计** | **{len(records)}** |\n\n| 类别 | Train | Validation | Custom Test |\n|---|---:|---:|---:|\n""" + "".join(
        f"| {cat} | {category_counts['train'].get(cat,0)} | {category_counts['validation'].get(cat,0)} | {category_counts['custom_test'].get(cat,0)} |\n"
        for cat in ["C1", "C2", "C3", "C4", "C5", "C6"]
    ) + f"""\n## 2. 与原有38条合并后的140条目标\n\n| 数据划分 | 现有记录 | 本轮新增 | 合并后数量 |\n|---|---:|---:|---:|\n| Train | 33 | 67 | 100 |\n| Validation | 5 | 15 | 20 |\n| Custom Test | 0 | 20 | 20 |\n| **合计** | **38** | **102** | **140** |\n\n合并后的六类全局配额：\n\n| 类别 | 最终数量 |\n|---|---:|\n""" + "".join(
        f"| {cat} | {combined_global_category_counts[cat]} |\n"
        for cat in ["C1", "C2", "C3", "C4", "C5", "C6"]
    ) + f"""\n官方40条测试任务仍是独立外部评估集，不计入140条自建数据；最终测试为Custom Test 20 + Official Test 40 = 60条。\n\n## 3. 数据隔离与来源核验\n\n- 本轮新增来源组：{len(seen_groups)}\n- 本轮新增用户：{len(seen_users)}\n- 本轮新增订单：{len(seen_orders)}\n- 合并后来源组：116\n- 与官方任务用户重叠：0\n- 与官方任务订单重叠：0\n- 数据库 SHA-256：`{db_hash}`\n\n每条任务的所有订单属于同一用户，且一个用户、订单、来源组只出现在一个新任务和一个数据划分中。\n""" + f"""\n## 4. 本轮补齐的设计缺口\n\n1. **C1 多个可行规格的歧义：** 对所有可用且满足全部硬约束的规格，按“软偏好满足数最多 → 价格最低”选择；共修正 {len(changed_c1)} 条记录的原计划目标规格。价格上限（若有）在候选筛选时生效。\n   - 修正任务：{', '.join(r['sample_id'] for r in changed_c1)}。\n2. **C4 修改任务缺少新规格：** 对 {len(c4_filled)} 条 C4 记录中的待处理订单修改任务，新增一个可用的同商品替代规格；排除当前项和干扰项，并在礼品卡场景下检查余额，按价差绝对值最小选择。\n   - 补齐任务：{', '.join(r['sample_id'] for r in c4_filled)}。\n3. **无官方种子来源：** 102条任务的 `seed_task_ids` 为空；新增 `source_split=synthetic_unreferenced`、`dataset_split`、`source_pool` 和独立的 `design_reference_task_ids`，不伪造官方任务血缘。\n4. **模拟器交互：** 每条任务补齐英文用户请求、身份信息、未知信息和交互阶段；确认拒绝、意图变更、条件不满足等场景被明确编码。\n5. **Tau2 任务定义：** 每条记录包含 `native_task_definition`，并且 `evaluation_criteria` 不为空；当前 Runner 仍需更新后才能使用。\n\n## 5. 预期写操作工具分布\n\n""" + "".join(f"- `{k}`：{v} 条参考动作\n" for k,v in sorted(write_tools.items())) + f"""\n## 6. 运行前仍未完成的工作\n\n- 当前 Runner 的 `seed_task_ids[0]` 假设必须移除，改为读取 `native_task_definition`。\n- Runner 必须根据 `dataset_split` 限制数据：Train/Validation/Custom Test 严格隔离。\n- 对 C4 pending-item modify、C1 pending-item modify 等任务，核实 Tau2 实际写后状态字段并补齐 DB Diff 断言；本报告没有猜测未核实字段。\n- 运行 Task.model_validate、单条 smoke、状态快照和统一 Evaluator 回归。\n- 连接 Safety Evaluator 与 Reward V4，完成合成和真实轨迹校准。\n- 所有记录当前 `validation.status=draft`，`reward_design_status=pending_pilot`，不可直接进入 SFT/GRPO。\n\n## 7. 文件说明\n\n- `dataset_v1_synthetic_task_records_v1.json`：102条完整结构化任务记录。\n- `dataset_v1_synthetic_task_records_v1.csv`：人工审阅清单。\n- `custom_task_record_schema_v2.json`：支持独立合成来源组和 Tau2 原生任务定义的新 Schema。\n- `build_synthetic_task_records_v1.py`：确定性构建脚本。\n\n**本轮只生成任务定义和静态证据，不运行模型、不修改官方数据、不宣称任务已通过真实 Rollout 验证。**\n"""
    (out / "dataset_v1_synthetic_task_records_v1_audit.md").write_text(report, encoding="utf-8")

    # JSON Schema validation, if jsonschema is installed.
    try:
        import jsonschema
        for rec in records:
            jsonschema.validate(rec, schema)
        print(f"JSON Schema validation passed: {len(records)} records")
    except ImportError:
        print("jsonschema not installed; schema validation skipped")

    print("records", len(records))
    print("split_counts", dict(split_counts))
    print("category_counts", {k: dict(v) for k, v in category_counts.items()})
    print("unique_source_groups", len(seen_groups), "unique_users", len(seen_users), "unique_orders", len(seen_orders))
    print("C1 plan variant changes", len(changed_c1), "C4 replacement variants filled", len(c4_filled))
    print("write_tool_reference_counts", dict(write_tools))
    print("db_sha256", db_hash)
    print("output", out)


if __name__ == "__main__":
    main()
