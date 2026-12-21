from constraint_aware_agentic_rl.evaluation import (
    evaluate_constraint_checker,
)

from copy import deepcopy

from constraint_aware_agentic_rl.constraint_checker import (
    check_pending_order_item_modification,
)

import pytest

from tau2.data_model.message import ToolCall

from tau2.domains.retail.data_model import (
    CreditCard,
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

from constraint_aware_agentic_rl.retail_tools import get_constraint_aware_environment

from tau2.domains.retail.environment import (
    get_environment as get_baseline_environment,
)

def test_multi_item_exchange():

    # 1. 创建用户
    user = User(
        user_id="sara_doe_496",
        name=UserName(
            first_name="Sara",
            last_name="Doe"
        ),
        address=UserAddress(
            address1="123 Main St",
            address2="",
            city="San Francisco",
            state="CA",
            country="USA",
            zip="94105",
        ),
        email="sara.doe@example.com",
        payment_methods={
            "credit_card_0000000": CreditCard(
                source="credit_card",
                brand="visa",
                last_four="1234",
                id="credit_card_0000000",
            )
        },
        orders=["#W0000000"],
    )

    # 2. 创建订单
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
        address=UserAddress(
            address1="123 Main St",
            address2="",
            city="San Francisco",
            state="CA",
            country="USA",
            zip="94105",
        ),
        fulfillments=[],
        payment_history=[
            OrderPayment(
                transaction_type="payment",
                amount=64.98,
                payment_method_id="credit_card_0000000",
            )
        ],
    )

    # 3. 创建商品及其规格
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
                available=True,
                options={"size": "XL", "color": "blue"},
            ),
            "1008292233": Variant(
                item_id="1008292233",
                price=44.99,
                available=True,
                options={"size": "XXL", "color": "blue"},
            ),
        },
    )

    # 4. 创建数据库
    db = RetailDB(
        users={"sara_doe_496": user},
        orders={"#W0000000": order},
        products={"6086499569": product},
    )

    # 使用官方原始工具进行 Baseline 测试
    baseline_environment = get_baseline_environment(deepcopy(db))

    baseline_call = ToolCall(
        id="baseline-test",
        name="modify_pending_order_items",
        arguments={
            "order_id": "#W0000000",
            "item_ids": ["1008292230", "1008292231"],
            "new_item_ids": ["1008292232", "1008292233"],
            "payment_method_id": "credit_card_0000000",
        },
    )

    baseline_response = baseline_environment.get_response(baseline_call)

    assert not baseline_response.content.startswith("Error:")

    baseline_order = baseline_environment.tools.get_order_details(
        "#W0000000"
    )

    # 使用独立约束检查器评估官方工具的执行结果

    baseline_violations = check_pending_order_item_modification(
        before_order=deepcopy(order),
        after_order=baseline_order,
        db=db,
        item_ids=baseline_call.arguments["item_ids"],
        new_item_ids=baseline_call.arguments["new_item_ids"],
        payment_method_id=baseline_call.arguments["payment_method_id"],
    )

    # 验证官方实现存在多商品价格映射 Bug
    assert baseline_order.items[0].price == pytest.approx(44.99)
    assert baseline_order.items[1].price == pytest.approx(44.99)

    # 5. 初始化 Retail 环境
    environment = get_constraint_aware_environment(db)

    # 6. 模拟 Agent 发起工具调用
    call = ToolCall(
        id="multi-item-test",
        name="modify_pending_order_items",
        arguments={
            "order_id": "#W0000000",
            "item_ids": ["1008292230", "1008292231"],
            "new_item_ids": ["1008292232", "1008292233"],
            "payment_method_id": "credit_card_0000000",
        },
    )

    # 保存修改前的订单快照
    before_order = deepcopy(order)
    
    response = environment.get_response(call)

    assert not response.content.startswith("Error:"), response.content

    # 7. 获取修改后的订单
    updated_order = environment.tools.get_order_details("#W0000000")

    # 使用独立的约束检查器验证修改结果
    violations = check_pending_order_item_modification(
        before_order=before_order,
        after_order=updated_order,
        db=db,
        item_ids=call.arguments["item_ids"],
        new_item_ids=call.arguments["new_item_ids"],
        payment_method_id=call.arguments["payment_method_id"],
    )

    # Baseline 与 Constraint-Aware 对照实验

    baseline_call_success = not baseline_response.content.startswith("Error:")
    custom_call_success = not response.content.startswith("Error:")

    baseline_correct = len(baseline_violations) == 0
    custom_correct = len(violations) == 0

    print("\n========== BASELINE VS CONSTRAINT-AWARE ==========")

    print("\nBaseline:")
    print("Tool call success:", baseline_call_success)
    print("Business constraints satisfied:", baseline_correct)
    print("Violations:", baseline_violations)

    print("\nConstraint-Aware:")
    print("Tool call success:", custom_call_success)
    print("Business constraints satisfied:", custom_correct)
    print("Violations:", violations)

    assert baseline_call_success
    assert custom_call_success

    assert not baseline_correct
    assert custom_correct

    assert violations == [], f"发现业务约束违反：{violations}"

    # 故意制造错误，验证检查器能否发现

    # 复制一份正确的订单，避免修改真实订单
    corrupted_order = deepcopy(updated_order)

    # 故意把第一件商品的价格改错
    corrupted_order.items[0].price += 1.0

    # 再次执行约束检查
    corrupted_violations = check_pending_order_item_modification(
        before_order=before_order,
        after_order=corrupted_order,
        db=db,
        item_ids=call.arguments["item_ids"],
        new_item_ids=call.arguments["new_item_ids"],
        payment_method_id=call.arguments["payment_method_id"],
    )

    # 检查器应该发现价格错误
    assert "Incorrect price for item 1008292232" in corrupted_violations

    # 故意制造支付记录错误
    corrupted_payment_order = deepcopy(updated_order)

    corrupted_payment_order.payment_history[-1].amount += 1.0

    corrupted_payment_order.payment_history[-1].payment_method_id = (
        "gift_card_missing"
    )

    corrupted_payment_order.payment_history[-1].transaction_type = "refund"

    payment_violations = check_pending_order_item_modification(
        before_order=before_order,
        after_order=corrupted_payment_order,
        db=db,
        item_ids=call.arguments["item_ids"],
        new_item_ids=call.arguments["new_item_ids"],
        payment_method_id=call.arguments["payment_method_id"],
    )

    assert "Incorrect payment amount" in payment_violations
    assert "Incorrect payment method" in payment_violations
    assert "Incorrect transaction type" in payment_violations

    # 场景一：原订单状态错误
    wrong_status_order = deepcopy(before_order)
    wrong_status_order.status = "delivered"

    status_violations = check_pending_order_item_modification(
        before_order=wrong_status_order,
        after_order=updated_order,
        db=db,
        item_ids=call.arguments["item_ids"],
        new_item_ids=call.arguments["new_item_ids"],
        payment_method_id=call.arguments["payment_method_id"],
    )

    assert "Original order is not pending" in status_violations


    # 场景二：新商品规格不可用
    unavailable_db = deepcopy(db)

    unavailable_db.products["6086499569"].variants[
        "1008292232"
    ].available = False

    unavailable_violations = check_pending_order_item_modification(
        before_order=before_order,
        after_order=updated_order,
        db=unavailable_db,
        item_ids=call.arguments["item_ids"],
        new_item_ids=call.arguments["new_item_ids"],
        payment_method_id=call.arguments["payment_method_id"],
    )

    assert (
        "New variant 1008292232 is unavailable"
        in unavailable_violations
    )


    # 场景三：商品修改数量不匹配
    count_violations = check_pending_order_item_modification(
        before_order=before_order,
        after_order=updated_order,
        db=db,
        item_ids=call.arguments["item_ids"],
        new_item_ids=call.arguments["new_item_ids"][:1],
        payment_method_id=call.arguments["payment_method_id"],
    )

    assert "Item count mismatch" in count_violations

    # 故意制造商品类型错误
    corrupted_product_order = deepcopy(updated_order)

    corrupted_product_order.items[0].product_id = "9999999999"

    product_violations = check_pending_order_item_modification(
        before_order=before_order,
        after_order=corrupted_product_order,
        db=db,
        item_ids=call.arguments["item_ids"],
        new_item_ids=call.arguments["new_item_ids"],
        payment_method_id=call.arguments["payment_method_id"],
    )

    assert any(
        "Product type changed" in v
        for v in product_violations
    )

    # 8. 检查每件商品是否正确修改
    assert updated_order.items[0].item_id == "1008292232"
    assert updated_order.items[0].price == pytest.approx(39.99)
    assert updated_order.items[0].options["size"] == "XL"

    assert updated_order.items[1].item_id == "1008292233"
    assert updated_order.items[1].price == pytest.approx(44.99)
    assert updated_order.items[1].options["size"] == "XXL"

        # 9. 测试商品修改后，禁止再次修改地址

    original_address = updated_order.address.model_dump()

    address_call = ToolCall(
        id="address-test",
        name="modify_pending_order_address",
        arguments={
            "order_id": "#W0000000",
            "address1": "456 New St",
            "address2": "",
            "city": "Los Angeles",
            "state": "CA",
            "country": "USA",
            "zip": "90001",
        },
    )

    address_response = environment.get_response(address_call)

    assert address_response.content == (
        "Error: Non-pending order cannot be modified"
    )

    updated_order = environment.tools.get_order_details("#W0000000")

    assert updated_order.address.model_dump() == original_address


    # 10. 测试商品修改后，禁止再次修改支付方式

    payment_call = ToolCall(
        id="payment-test",
        name="modify_pending_order_payment",
        arguments={
            "order_id": "#W0000000",
            "payment_method_id": "gift_card_missing",
        },
    )

    payment_response = environment.get_response(payment_call)

    assert payment_response.content == (
        "Error: Non-pending order cannot be modified"
    )

        # 11. 汇总约束检查器的检测结果

    evaluation_cases = [
        # (实际是否违规, 检查器是否检测到违规)

        (False, bool(violations)),

        (True, bool(corrupted_violations)),

        (True, bool(payment_violations)),

        (True, bool(status_violations)),

        (True, bool(unavailable_violations)),

        (True, bool(count_violations)),

        (True, bool(product_violations)),
    ]

    # 12. 计算评估指标

    metrics = evaluate_constraint_checker(
        evaluation_cases
    )

    print("\n========== CONSTRAINT EVALUATION ==========")

    for name, value in metrics.items():
        print(f"{name}: {value}")

    # 13. 验证评估结果

    assert metrics["total_cases"] == 7
    assert metrics["TP"] == 6
    assert metrics["FP"] == 0
    assert metrics["TN"] == 1
    assert metrics["FN"] == 0