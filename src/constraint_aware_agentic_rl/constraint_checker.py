from math import isclose

from tau2.domains.retail.data_model import Order, RetailDB


def check_pending_order_item_modification(
    before_order: Order,
    after_order: Order,
    db: RetailDB,
    item_ids: list[str],
    new_item_ids: list[str],
    payment_method_id: str,
) -> list[str]:

    violations = []

    # 1. 检查原订单状态
    if before_order.status != "pending":
        violations.append("Original order is not pending")

    # 2. 检查商品数量
    if len(item_ids) != len(new_item_ids):
        violations.append("Item count mismatch")
        return violations

    # 3. 检查订单基本信息
    if before_order.order_id != after_order.order_id:
        violations.append("Order ID changed")

    if len(before_order.items) != len(after_order.items):
        violations.append("Order item count changed")
        return violations

    # 4. 检查订单状态
    if after_order.status != "pending (item modified)":
        violations.append("Incorrect order status")

    # 5. 定位原订单中需要修改的商品
    remaining_indices = list(range(len(before_order.items)))
    selected_indices = []

    for item_id in item_ids:

        match_index = next(
            (
                i for i in remaining_indices
                if before_order.items[i].item_id == item_id
            ),
            None,
        )

        if match_index is None:
            violations.append(
                f"Original item {item_id} does not exist"
            )
        else:
            selected_indices.append(match_index)
            remaining_indices.remove(match_index)

    if len(selected_indices) != len(item_ids):
        return violations

    # 6. 检查每件商品的修改结果
    expected_diff_price = 0.0
    can_verify_payment = True

    for index, new_item_id in zip(
        selected_indices,
        new_item_ids,
    ):

        old_item = before_order.items[index]
        new_item = after_order.items[index]

        if new_item.product_id != old_item.product_id:
            violations.append(
                f"Product type changed for item {new_item_id}"
            )

        product = db.products.get(old_item.product_id)

        if product is None:
            violations.append("Product does not exist")
            can_verify_payment = False
            continue

        variant = product.variants.get(new_item_id)

        if variant is None:
            violations.append(
                f"New variant {new_item_id} does not exist"
            )
            can_verify_payment = False
            continue

        expected_diff_price += variant.price - old_item.price

        if not variant.available:
            violations.append(
                f"New variant {new_item_id} is unavailable"
            )

        if old_item.item_id == new_item_id:
            violations.append(
                "New item ID is identical to old item ID"
            )

        if new_item.item_id != new_item_id:
            violations.append(
                f"Incorrect item mapping: {new_item_id}"
            )

        if not isclose(
            new_item.price,
            variant.price,
            abs_tol=1e-6,
        ):
            violations.append(
                f"Incorrect price for item {new_item_id}"
            )

        if new_item.options != variant.options:
            violations.append(
                f"Incorrect options for item {new_item_id}"
            )

    # 7. 检查未修改商品
    for index in remaining_indices:

        if after_order.items[index] != before_order.items[index]:
            violations.append(
                f"Unmodified item at index {index} was changed"
            )

    # 8. 检查支付记录
    if can_verify_payment:

        expected_transaction_type = (
            "payment" if expected_diff_price > 0 else "refund"
        )

        original_payment_count = len(before_order.payment_history)

        if len(after_order.payment_history) != original_payment_count + 1:
            violations.append(
                "Payment history should contain exactly one new record"
            )

        if (
            after_order.payment_history[:original_payment_count]
            != before_order.payment_history
        ):
            violations.append(
                "Original payment history was modified"
            )

        if len(after_order.payment_history) > original_payment_count:

            new_payment = after_order.payment_history[
                original_payment_count
            ]

            if new_payment.transaction_type != expected_transaction_type:
                violations.append(
                    "Incorrect transaction type"
                )

            if not isclose(
                new_payment.amount,
                abs(expected_diff_price),
                abs_tol=1e-6,
            ):
                violations.append(
                    "Incorrect payment amount"
                )

            if new_payment.payment_method_id != payment_method_id:
                violations.append(
                    "Incorrect payment method"
                )

    return violations