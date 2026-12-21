from typing import List, Optional

from tau2.domains.retail.data_model import (
    GiftCard,
    Order,
    OrderPayment,
    RetailDB,
)

from tau2.domains.retail.tools import RetailTools

from tau2.domains.retail.utils import (
    RETAIL_DB_PATH,
    RETAIL_POLICY_PATH,
)

from tau2.environment.environment import Environment

from tau2.environment.toolkit import (
    ToolType,
    is_tool,
)


class ConstraintAwareRetailTools(RetailTools):

    @is_tool(ToolType.WRITE)
    def modify_pending_order_items(
        self,
        order_id: str,
        item_ids: List[str],
        new_item_ids: List[str],
        payment_method_id: str,
    ) -> Order:

        # 1. 检查订单状态
        order = self._get_order(order_id)

        if order.status != "pending":
            raise ValueError(
                "Non-pending order cannot be modified"
            )

        # 2. 检查商品数量
        if len(item_ids) != len(new_item_ids):
            raise ValueError(
                "The number of items to be exchanged should match"
            )

        # 3. 找到订单中需要修改的商品
        remaining_items = list(order.items)
        selected_items = []

        for item_id in item_ids:

            match_index = next(
                (
                    i
                    for i, item in enumerate(remaining_items)
                    if item.item_id == item_id
                ),
                None,
            )

            if match_index is None:
                raise ValueError(f"{item_id} not found")

            selected_items.append(
                remaining_items.pop(match_index)
            )

        # 4. 验证新规格并计算价格差
        replacements = []
        diff_price = 0.0

        for item, new_item_id in zip(
            selected_items,
            new_item_ids,
        ):

            if item.item_id == new_item_id:
                raise ValueError(
                    "The new item id should be different from the old item id"
                )

            variant = self._get_variant(
                item.product_id,
                new_item_id,
            )

            if not variant.available:
                raise ValueError(
                    f"New item {new_item_id} is unavailable"
                )

            diff_price += variant.price - item.price

            # 保存商品对象与它对应的新规格
            replacements.append((item, variant))

        diff_price = round(diff_price, 2)

        # 5. 检查支付方式
        payment_method = self._get_payment_method(
            order.user_id,
            payment_method_id,
        )

        if (
            isinstance(payment_method, GiftCard)
            and payment_method.balance < diff_price
        ):
            raise ValueError(
                "Insufficient gift card balance"
            )

        # 6. 记录支付或退款
        order.payment_history.append(
            OrderPayment(
                transaction_type=(
                    "payment" if diff_price > 0 else "refund"
                ),
                amount=abs(diff_price),
                payment_method_id=payment_method_id,
            )
        )

        if isinstance(payment_method, GiftCard):
            payment_method.balance -= diff_price
            payment_method.balance = round(
                payment_method.balance,
                2,
            )

        # 7. 分别修改每件商品
        for item, variant in replacements:

            item.item_id = variant.item_id
            item.price = variant.price
            item.options = variant.options

        # 8. 修改订单状态
        order.status = "pending (item modified)"

        return order

    def _is_pending_order(self, order: Order) -> bool:
        """
        Strictly check whether an order is still pending.
        Modified orders are not eligible for further modifications.
        """
        return order.status == "pending"

def get_constraint_aware_environment(
    db: Optional[RetailDB] = None,
) -> Environment:

    if db is None:
        db = RetailDB.load(RETAIL_DB_PATH)

    tools = ConstraintAwareRetailTools(db)

    with open(
        RETAIL_POLICY_PATH,
        "r",
        encoding="utf-8",
    ) as fp:
        policy = fp.read()

    return Environment(
        domain_name="retail",
        policy=policy,
        tools=tools,
    )