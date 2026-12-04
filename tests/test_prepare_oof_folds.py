from scripts.prepare_oof_folds import (
    build_nested_fold_specs,
    stratified_folds,
    stratified_selector_split,
)


def _sample_ids(positive: int, negative: int):
    positive_ids = [f"positive-{index}" for index in range(positive)]
    negative_ids = [f"negative-{index}" for index in range(negative)]
    image_ids = positive_ids + negative_ids
    labels = {
        **{image_id: True for image_id in positive_ids},
        **{image_id: False for image_id in negative_ids},
    }
    return image_ids, labels


def test_five_folds_are_deterministic_disjoint_and_lesion_stratified():
    image_ids, labels = _sample_ids(314, 69)

    folds = stratified_folds(image_ids, labels, fold_count=5, seed=42)
    repeated = stratified_folds(image_ids, labels, fold_count=5, seed=42)

    assert folds == repeated
    assert sorted(map(len, folds)) == [76, 76, 77, 77, 77]
    assert sorted(image_id for fold in folds for image_id in fold) == sorted(image_ids)
    assert all(
        62 <= sum(labels[image_id] for image_id in fold) <= 63
        for fold in folds
    )
    assert all(
        13 <= sum(not labels[image_id] for image_id in fold) <= 14
        for fold in folds
    )


def test_selector_split_is_disjoint_and_preserves_every_image():
    image_ids, labels = _sample_ids(314, 69)

    train_ids, valid_ids = stratified_selector_split(
        image_ids, labels, valid_fraction=0.2, seed=43
    )

    assert len(train_ids) == 307
    assert len(valid_ids) == 76
    assert not set(train_ids) & set(valid_ids)
    assert set(train_ids) | set(valid_ids) == set(image_ids)
    assert sum(labels[image_id] for image_id in valid_ids) == 62
    assert sum(not labels[image_id] for image_id in valid_ids) == 14


def test_nested_folds_keep_selector_validation_out_of_all_base_training():
    image_ids, labels = _sample_ids(314, 69)
    selector_train_ids, selector_valid_ids = stratified_selector_split(
        image_ids, labels, valid_fraction=0.2, seed=43
    )

    specs = build_nested_fold_specs(
        image_ids,
        labels,
        selector_train_ids,
        selector_valid_ids,
        fold_count=5,
        seed=42,
    )

    assert len(specs) == 6
    oof_specs = specs[:5]
    validation_spec = specs[5]
    assert [spec["name"] for spec in oof_specs] == [
        "fold-0",
        "fold-1",
        "fold-2",
        "fold-3",
        "fold-4",
    ]
    assert all(
        spec["role"] == "selector-train-oof"
        and not set(spec["training_image_ids"]) & set(selector_valid_ids)
        and not set(spec["image_ids"]) & set(spec["training_image_ids"])
        for spec in oof_specs
    )
    assert set(
        image_id
        for spec in oof_specs
        for image_id in spec["image_ids"]
    ) == set(selector_train_ids)
    assert all(
        sum(labels[image_id] for image_id in spec["image_ids"]) in (50, 51)
        for spec in oof_specs
    )
    assert validation_spec["role"] == "selector-validation"
    assert set(validation_spec["image_ids"]) == set(selector_valid_ids)
    assert set(validation_spec["training_image_ids"]) == set(selector_train_ids)
    assert not set(validation_spec["image_ids"]) & set(
        validation_spec["training_image_ids"]
    )
