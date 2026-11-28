from docclass.taxonomy import DESCRIPTIONS, RVL_CDIP_MAP, DocType, taxonomy_prompt


def test_every_type_has_a_description():
    assert set(DESCRIPTIONS) == set(DocType)


def test_rvl_map_covers_all_sixteen_classes():
    assert len(RVL_CDIP_MAP) == 16


def test_every_type_except_receipt_has_an_rvl_source():
    mapped = {t for t in RVL_CDIP_MAP.values() if t is not None}
    assert mapped == set(DocType) - {DocType.RECEIPT}


def test_prompt_lists_every_type():
    prompt = taxonomy_prompt()
    for t in DocType:
        assert f"- {t.value}:" in prompt
