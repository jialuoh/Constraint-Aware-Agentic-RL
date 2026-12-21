from tau2.domains.retail.data_model import Order, RetailDB

from constraint_aware_agentic_rl.constraint_checker import (
    check_pending_order_item_modification,
)

from constraint_aware_agentic_rl.task_constraint_checker import (
    check_task_constraints,
)


def evaluate_order_modification(
    before_order: Order,
    after_order: Order,
    db: RetailDB,
    item_ids: list[str],
    new_item_ids: list[str],
    payment_method_id: str,
    task_constraints: dict,
) -> dict:

    # 1. 检查业务硬约束
    business_violations = check_pending_order_item_modification(
        before_order=before_order,
        after_order=after_order,
        db=db,
        item_ids=item_ids,
        new_item_ids=new_item_ids,
        payment_method_id=payment_method_id,
    )

    # 2. 检查用户任务约束
    task_violations = check_task_constraints(
        after_order=after_order,
        new_item_ids=new_item_ids,
        task_constraints=task_constraints,
        item_ids=item_ids,
    )

    # 3. 综合评估
    return {
        "business_constraints_passed": (
            len(business_violations) == 0
        ),
        "business_violations": business_violations,

        "task_constraints_passed": (
            len(task_violations) == 0
        ),
        "task_violations": task_violations,

        "overall_passed": (
            len(business_violations) == 0
            and len(task_violations) == 0
        ),
    }