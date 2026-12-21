from math import isfinite
from numbers import Real

from tau2.domains.retail.data_model import Order


def validate_hard_constraints(
    hard_constraints: dict,
):
    """检查硬约束的数据格式。"""

    if not isinstance(hard_constraints, dict):
        return ["Invalid hard_constraints format"], {}, None

    required_options = hard_constraints.get(
        "required_options", {}
    )

    if not isinstance(required_options, dict):
        return ["Invalid required_options format"], {}, None

    max_price = hard_constraints.get("max_price")

    if max_price is not None:
        if (
            isinstance(max_price, bool)
            or not isinstance(max_price, Real)
            or not isfinite(float(max_price))
            or max_price < 0
        ):
            return ["Invalid max_price"], {}, None

    return [], required_options, max_price


def check_one_item(
    item,
    item_id: str,
    required_options: dict,
    max_price,
) -> list[str]:

    violations = []

    # 1. 检查商品属性
    options = item.options or {}

    if not isinstance(options, dict):
        return [f"Item {item_id}: Invalid options format"]

    for option, expected_value in required_options.items():

        actual_value = options.get(option)

        if actual_value != expected_value:
            violations.append(
                f"Item {item_id}: "
                f"{option} mismatch, "
                f"expected {expected_value}, "
                f"got {actual_value}"
            )

    # 2. 检查商品价格
    if max_price is not None:

        price = item.price

        if (
            isinstance(price, bool)
            or not isinstance(price, Real)
            or not isfinite(float(price))
        ):
            violations.append(
                f"Item {item_id}: Invalid price"
            )

        elif price > max_price:
            violations.append(
                f"Item {item_id}: "
                f"price {price} exceeds maximum {max_price}"
            )

    return violations


def check_task_constraints(
    after_order: Order,
    new_item_ids: list[str],
    task_constraints: dict,
    item_ids: list[str] | None = None,
) -> list[str]:

    violations = []

    if not isinstance(task_constraints, dict):
        return ["Invalid task_constraints format"]

    if not isinstance(new_item_ids, list):
        return ["Invalid new_item_ids format"]

    if not hasattr(after_order, "items"):
        return ["Invalid after_order"]

    # ==================================================
    # 模式一：每件商品独立约束
    # ==================================================

    if "item_constraints" in task_constraints:

        item_constraints = task_constraints["item_constraints"]

        if not isinstance(item_constraints, list):
            return ["Invalid item_constraints format"]

        if item_ids is None:
            return ["item_ids is required for per-item constraints"]

        if not isinstance(item_ids, list):
            return ["Invalid item_ids format"]

        if len(item_ids) != len(new_item_ids):
            return ["Item count mismatch"]

        if len(item_constraints) != len(item_ids):
            return ["Item constraint count mismatch"]

        # 防止重复商品 ID 导致匹配到同一件商品
        remaining_indices = list(range(len(after_order.items)))

        for old_id, new_id, constraint in zip(
            item_ids,
            new_item_ids,
            item_constraints,
        ):

            if not isinstance(constraint, dict):
                violations.append(
                    f"Invalid constraint for item {old_id}"
                )
                continue

            # 检查约束是否对应正确的原商品
            if constraint.get("original_item_id") != old_id:
                violations.append(
                    f"Constraint mapping mismatch for {old_id}"
                )

            # 获取当前商品自己的硬约束
            hard_constraints = constraint.get(
                "hard_constraints", {}
            )

            errors, required_options, max_price = (
                validate_hard_constraints(hard_constraints)
            )

            if errors:
                violations.extend(errors)
                continue

            # 找到对应的修改后商品
            match_index = next(
                (
                    i for i in remaining_indices
                    if after_order.items[i].item_id == new_id
                ),
                None,
            )

            if match_index is None:
                violations.append(
                    f"Replacement item {new_id} not found"
                )
                continue

            remaining_indices.remove(match_index)

            item = after_order.items[match_index]

            violations.extend(
                check_one_item(
                    item=item,
                    item_id=new_id,
                    required_options=required_options,
                    max_price=max_price,
                )
            )

        return violations

    # ==================================================
    # 模式二：兼容旧版本的全局约束
    # ==================================================

    hard_constraints = {
        "required_options": task_constraints.get(
            "required_options", {}
        ),
        "max_price": task_constraints.get(
            "max_price_per_item"
        ),
    }

    errors, required_options, max_price = (
        validate_hard_constraints(hard_constraints)
    )

    if errors:
        return errors

    remaining_indices = list(range(len(after_order.items)))

    for item_id in new_item_ids:

        match_index = next(
            (
                i for i in remaining_indices
                if after_order.items[i].item_id == item_id
            ),
            None,
        )

        if match_index is None:
            violations.append(
                f"Replacement item {item_id} not found"
            )
            continue

        remaining_indices.remove(match_index)

        violations.extend(
            check_one_item(
                item=after_order.items[match_index],
                item_id=item_id,
                required_options=required_options,
                max_price=max_price,
            )
        )

    return violations