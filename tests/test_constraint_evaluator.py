from types import SimpleNamespace

from constraint_aware_agentic_rl.constraint_evaluator import (
    evaluate_order_modification,
)


PAYMENT_METHOD_ID = "credit_card_0000000"

TASK_CONSTRAINTS = {
    "item_constraints": [
        {
            "original_item_id": "old",
            "hard_constraints": {
                "required_options": {
                    "color": "silver",
                    "processor": "i5",
                },
                "max_price": 1000,
            },
        }
    ]
}


def make_case(
    after_price=900,
    variant_price=900,
    available=True,
):

    # 原商品
    before_item = SimpleNamespace(
        item_id="old",
        product_id="p1",
        price=800,
        options={
            "color": "black",
            "processor": "i5",
        },
    )

    # 修改后的商品
    after_item = SimpleNamespace(
        item_id="new",
        product_id="p1",
        price=after_price,
        options={
            "color": "silver",
            "processor": "i5",
        },
    )

    # 商品数据库中的新规格
    variant = SimpleNamespace(
        item_id="new",
        price=variant_price,
        available=available,
        options={
            "color": "silver",
            "processor": "i5",
        },
    )

    # 原始支付记录
    original_payment = SimpleNamespace(
        transaction_type="payment",
        amount=800,
        payment_method_id="original_card",
    )

    # 计算差价
    price_difference = round(variant_price - 800, 2)

    # 新增支付或退款记录
    new_payment = SimpleNamespace(
        transaction_type=(
            "payment" if price_difference > 0 else "refund"
        ),
        amount=abs(price_difference),
        payment_method_id=PAYMENT_METHOD_ID,
    )

    # 修改前的订单
    before_order = SimpleNamespace(
        order_id="#W0001",
        status="pending",
        items=[before_item],
        payment_history=[original_payment],
    )

    # 修改后的订单
    after_order = SimpleNamespace(
        order_id="#W0001",
        status="pending (item modified)",
        items=[after_item],
        payment_history=[
            original_payment,
            new_payment,
        ],
    )

    # 模拟数据库
    db = SimpleNamespace(
        products={
            "p1": SimpleNamespace(
                variants={
                    "new": variant,
                }
            )
        }
    )

    return before_order, after_order, db


def test_both_constraints_pass():

    before, after, db = make_case()

    result = evaluate_order_modification(
        before_order=before,
        after_order=after,
        db=db,
        item_ids=["old"],
        new_item_ids=["new"],
        payment_method_id=PAYMENT_METHOD_ID,
        task_constraints=TASK_CONSTRAINTS,
    )

    assert result["business_constraints_passed"]
    assert result["task_constraints_passed"]
    assert result["overall_passed"]


def test_business_constraint_violation():

    before, after, db = make_case(
        available=False,
    )

    result = evaluate_order_modification(
        before_order=before,
        after_order=after,
        db=db,
        item_ids=["old"],
        new_item_ids=["new"],
        payment_method_id=PAYMENT_METHOD_ID,
        task_constraints=TASK_CONSTRAINTS,
    )

    assert not result["business_constraints_passed"]
    assert result["task_constraints_passed"]
    assert not result["overall_passed"]


def test_task_constraint_violation():

    before, after, db = make_case(
        after_price=1100,
        variant_price=1100,
    )

    result = evaluate_order_modification(
        before_order=before,
        after_order=after,
        db=db,
        item_ids=["old"],
        new_item_ids=["new"],
        payment_method_id=PAYMENT_METHOD_ID,
        task_constraints=TASK_CONSTRAINTS,
    )

    assert result["business_constraints_passed"]
    assert not result["task_constraints_passed"]
    assert not result["overall_passed"]