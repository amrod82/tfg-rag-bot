def test_sistema_juez_se_formatea():
    from eval.juez import SISTEMA_JUEZ
    s = SISTEMA_JUEZ.format(nombre="Juego X")
    assert "Juego X" in s and '"nota": 2' in s