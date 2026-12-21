from types import SimpleNamespace

from constraint_aware_agentic_rl.task_constraint_checker import (
    check_task_constraints,
)


def make_item(item_id, price, options):

    return SimpleNamespace(
        item_id=item_id,
        price=price,
        options=options,
    )


def make_order(item_id, price, options):

    return SimpleNamespace(
        items=[
            make_item(item_id, price, options)
        ]
    )


# ==========================================
# 旧版全局约束测试
# ==========================================

TASK_CONSTRAINTS = {
    "required_options": {
        "color": "silver",
        "processor": "i5",
    },
    "max_price_per_item": 1000,
}


def test_all_constraints_satisfied():

    order = make_order(
        "1001",
        900,
        {
            "color": "silver",
            "processor": "i5",
        },
    )

    violations = check_task_constraints(
        order,
        ["1001"],
        TASK_CONSTRAINTS,
    )

    assert violations == []


def test_attribute_mismatch():

    order = make_order(
        "1001",
        900,
        {
            "color": "black",
            "processor": "i5",
        },
    )

    violations = check_task_constraints(
        order,
        ["1001"],
        TASK_CONSTRAINTS,
    )

    assert any("color mismatch" in v for v in violations)


def test_price_exceeds_limit():

    order = make_order(
        "1001",
        1100,
        {
            "color": "silver",
            "processor": "i5",
        },
    )

    violations = check_task_constraints(
        order,
        ["1001"],
        TASK_CONSTRAINTS,
    )

    assert any("price" in v for v in violations)


def test_replacement_item_not_found():

    order = make_order(
        "1001",
        900,
        {
            "color": "silver",
            "processor": "i5",
        },
    )

    violations = check_task_constraints(
        order,
        ["9999"],
        TASK_CONSTRAINTS,
    )

    assert any("not found" in v for v in violations)


# ==========================================
# 新版独立商品约束测试
# ==========================================

def make_multi_item_order(
    second_color="black",
    second_price=450,
):

    return SimpleNamespace(
        items=[
            make_item(
                "new_1",
                900,
                {"color": "silver"},
            ),
            make_item(
                "new_2",
                second_price,
                {"color": second_color},
            ),
        ]
    )


PER_ITEM_CONSTRAINTS = {
    "item_constraints": [
        {
            "original_item_id": "old_1",
            "hard_constraints": {
                "required_options": {
                    "color": "silver",
                },
                "max_price": 1000,
            },
        },
        {
            "original_item_id": "old_2",
            "hard_constraints": {
                "required_options": {
                    "color": "black",
                },
                "max_price": 500,
            },
        },
    ]
}


def test_per_item_constraints_satisfied():

    order = make_multi_item_order()

    violations = check_task_constraints(
        after_order=order,
        item_ids=["old_1", "old_2"],
        new_item_ids=["new_1", "new_2"],
        task_constraints=PER_ITEM_CONSTRAINTS,
    )

    assert violations == []


def test_per_item_constraints_are_independent():

    order = make_multi_item_order(
        second_color="black",
        second_price=600,
    )

    violations = check_task_constraints(
        after_order=order,
        item_ids=["old_1", "old_2"],
        new_item_ids=["new_1", "new_2"],
        task_constraints=PER_ITEM_CONSTRAINTS,
    )

    assert any("new_2" in v and "price" in v for v in violations)

    assert not any(
        "new_1" in v for v in violations
    )


def test_per_item_mapping_mismatch():

    order = make_multi_item_order()

    invalid_constraints = {
        "item_constraints": [
            {
                "original_item_id": "wrong_id",
                "hard_constraints": {
                    "required_options": {
                        "color": "silver",
                    }
                },
            },
            PER_ITEM_CONSTRAINTS["item_constraints"][1],
        ]
    }

    violations = check_task_constraints(
        after_order=order,
        item_ids=["old_1", "old_2"],
        new_item_ids=["new_1", "new_2"],
        task_constraints=invalid_constraints,
    )

    assert any("mapping mismatch" in v for v in violations)


def test_per_item_constraint_count_mismatch():

    order = make_multi_item_order()

    invalid_constraints = {
        "item_constraints": [
            PER_ITEM_CONSTRAINTS["item_constraints"][0]
        ]
    }

    violations = check_task_constraints(
        after_order=order,
        item_ids=["old_1", "old_2"],
        new_item_ids=["new_1", "new_2"],
        task_constraints=invalid_constraints,
    )

    assert any("count mismatch" in v for v in violations)