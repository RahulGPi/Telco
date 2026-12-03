def test_package_imports() -> None:
    import telco_rag
    import telco_rag.corpus
    import telco_rag.eval
    import telco_rag.synth
    import telco_rag.utils

    assert telco_rag is not None
