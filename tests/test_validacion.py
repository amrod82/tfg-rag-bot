"""Pruebas unitarias para eval.validacion: muestra, acuerdo y kappa de Cohen (sin GPU)."""
import pytest

from eval.validacion import acuerdo, kappa, muestra


def test_acuerdo_y_kappa_perfectos():
    p = [(0, 0), (1, 1), (2, 2), (2, 2)]
    assert acuerdo(p) == 1.0
    assert kappa(p) == pytest.approx(1.0)


def test_kappa_a_mano():
    # 3 de 4 coinciden: p_o = 0.75.
    # Humano: 2,2,0,0 → P(2)=0.5, P(0)=0.5. Juez: 2,2,0,2 → P(2)=0.75, P(0)=0.25.
    # p_e = 0.5·0.75 + 0.5·0.25 = 0.5  →  κ = (0.75 - 0.5) / (1 - 0.5) = 0.5
    p = [(2, 2), (2, 2), (0, 0), (0, 2)]
    assert acuerdo(p) == pytest.approx(0.75)
    assert kappa(p) == pytest.approx(0.5)


def test_muestra_estratificada_y_reproducible():
    regs = [{"id": f"{c}-{i:02d}", "conjunto": c, "juicio": {"nota": 2}}
            for c in ("reglamento", "faq") for i in range(15)]
    regs.append({"id": "sin-juicio", "conjunto": "faq"})        # no juzgada: nunca se elige
    m = muestra(regs, 10)
    assert len(m) == 10
    assert sum(r["conjunto"] == "faq" for r in m) == 5
    assert all("juicio" in r for r in m)
    assert [r["id"] for r in muestra(list(reversed(regs)), 10)] == [r["id"] for r in m]   # no depende del orden
