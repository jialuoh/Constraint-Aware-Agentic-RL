import copy
import pytest

from tau2.data_model.message import ToolCall

from tau2.domains.retail.data_model import (
    CreditCard,
    GiftCard,
    Order,
    OrderItem,
    OrderPayment,
    Product,
    RetailDB,
    User,
    UserAddress,
    UserName,
    Variant,
)

from constraint_aware_agentic_rl.retail_tools import (
    get_constraint_aware_environment,
)


# ==========================================
# 1. 创建统一测试环境
# ==========================================

def build_environment(
    unavailable_item_id=None,
    gift_card_balance=None,
):

    address = UserAddress(
        address1="123 Main St",
        address2="",
        city="San Francisco",
        state="CA",
        country="USA",
        zip="94105",
    )

    payment_methods = {
        "credit_card_0000000": CreditCard(
            source="credit_card",
            brand="visa",
            last_four="1234",
            id="credit_card_0000000",
        )
    }

    if gift_card_balance is not None:
        payment_methods["gift_card_0000000"] = GiftCard(
            source="gift_card",
            balance=gift_card_balance,
            id="gift_card_0000000",
        )

    user = User(
        user_id="sara_doe_496",
        name=UserName(
            first_name="Sara",
            last_name="Doe",
        ),
        address=address,
        email="sara.doe@example.com",
        payment_methods=payment_methods,
        orders=["#W0000000"],
    )

    order = Order(
        order_id="#W0000000",
        user_id="sara_doe_496",
        status="pending",
        items=[
            OrderItem(
                name="Classic T-Shirt",
                product_id="6086499569",
                item_id="1008292230",
                price=29.99,
                options={"size": "M", "color": "blue"},
            ),
            OrderItem(
                name="Classic T-Shirt",
                product_id="6086499569",
                item_id="1008292231",
                price=34.99,
                options={"size": "L", "color": "blue"},
            ),
        ],
        address=address,
        fulfillments=[],
        payment_history=[
            OrderPayment(
                transaction_type="payment",
                amount=64.98,
                payment_method_id="credit_card_0000000",
            )
        ],
    )

    product = Product(
        product_id="6086499569",
        name="Classic T-Shirt",
        variants={
            "1008292230": Variant(
                item_id="1008292230",
                price=29.99,
                available=True,
                options={"size": "M", "color": "blue"},
            ),
            "1008292231": Variant(
                item_id="1008292231",
                price=34.99,
                available=True,
                options={"size": "L", "color": "blue"},
            ),
            "1008292232": Variant(
                item_id="1008292232",
                price=39.99,
                available=unavailable_item_id != "1008292232",
                options={"size": "XL", "color": "blue"},
            ),
            "1008292233": Variant(
                item_id="1008292233",
                price=44.99,
                available=unavailable_item_id != "1008292233",
                options={"size": "XXL", "color": "blue"},
            ),
        },
    )

    db = RetailDB(
        users={"sara_doe_496": user},
        orders={"#W0000000": order},
        products={"6086499569": product},
    )

    environment = get_constraint_aware_environment(db)

    return environment, db


# ==========================================
# 2. 模拟 Agent 调用工具
# ==========================================

def call_modify(
    environment,
    item_ids,
    new_item_ids,
    payment_method_id="credit_card_0000000",
):

    call = ToolCall(
        id="constraint-test",
        name="modify_pending_order_items",
        arguments={
            "order_id": "#W0000000",
            "item_ids": item_ids,
            "new_item_ids": new_item_ids,
            "payment_method_id": payment_method_id,
        },
    )

    return environment.get_response(call)


# ==========================================
# 3. 商品约束测试
# ==========================================

# 测试1：修改商品数量不匹配
def test_item_count_mismatch():

    environment, db = build_environment()

    response = call_modify(
        environment,
        ["1008292230"],
        ["1008292232", "1008292233"],
    )

    assert response.content.startswith("Error:")


# 测试2：原订单中不存在指定商品
def test_original_item_not_found():

    environment, db = build_environment()

    response = call_modify(
        environment,
        ["9999999999"],
        ["1008292232"],
    )

    assert response.content.startswith("Error:")


# 测试3：新商品规格不存在
def test_new_variant_not_found():

    environment, db = build_environment()

    response = call_modify(
        environment,
        ["1008292230"],
        ["9999999999"],
    )

    assert response.content.startswith("Error:")


# 测试4：新商品规格不可用
def test_new_variant_unavailable():

    environment, db = build_environment(
        unavailable_item_id="1008292232"
    )

    response = call_modify(
        environment,
        ["1008292230"],
        ["1008292232"],
    )

    assert response.content.startswith("Error:")


# 测试5：失败原子性
def test_failed_operation_is_atomic():

    environment, db = build_environment()

    before_order = copy.deepcopy(
        db.orders["#W0000000"]
    )

    response = call_modify(
        environment,
        ["1008292230", "1008292231"],
        ["1008292232", "9999999999"],
    )

    assert response.content.startswith("Error:")

    after_order = db.orders["#W0000000"]

    assert after_order == before_order


# ==========================================
# 4. 支付约束测试
# ==========================================

# 测试6：礼品卡余额不足
def test_gift_card_insufficient_balance_is_atomic():

    environment, db = build_environment(
        gift_card_balance=5.0
    )

    before_order = copy.deepcopy(
        db.orders["#W0000000"]
    )

    before_balance = db.users[
        "sara_doe_496"
    ].payment_methods["gift_card_0000000"].balance

    response = call_modify(
        environment,
        ["1008292230"],
        ["1008292232"],
        payment_method_id="gift_card_0000000",
    )

    assert response.content.startswith("Error:")

    assert db.orders["#W0000000"] == before_order

    after_balance = db.users[
        "sara_doe_496"
    ].payment_methods["gift_card_0000000"].balance

    assert after_balance == before_balance


# 测试7：商品降价，礼品卡退款
def test_gift_card_refund_for_price_decrease():

    environment, db = build_environment(
        gift_card_balance=10.0
    )

    response = call_modify(
        environment,
        ["1008292231"],
        ["1008292230"],
        payment_method_id="gift_card_0000000",
    )

    assert not response.content.startswith("Error:")

    gift_card = db.users[
        "sara_doe_496"
    ].payment_methods["gift_card_0000000"]

    assert gift_card.balance == pytest.approx(15.0)

    order = db.orders["#W0000000"]

    assert order.payment_history[-1].transaction_type == "refund"

    assert order.payment_history[-1].amount == pytest.approx(5.0)


# 测试8：商品涨价，礼品卡支付
def test_gift_card_payment_for_price_increase():

    environment, db = build_environment(
        gift_card_balance=50.0
    )

    response = call_modify(
        environment,
        ["1008292230"],
        ["1008292232"],
        payment_method_id="gift_card_0000000",
    )

    assert not response.content.startswith("Error:")

    gift_card = db.users[
        "sara_doe_496"
    ].payment_methods["gift_card_0000000"]

    assert gift_card.balance == pytest.approx(40.0)

    order = db.orders["#W0000000"]

    assert order.payment_history[-1].transaction_type == "payment"

    assert order.payment_history[-1].amount == pytest.approx(10.0)