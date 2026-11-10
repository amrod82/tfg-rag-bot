from ingest.extract import nivel_linea

def test_nivel_linea():
    n = {24.0: 1, 12.0: 2, 10.0: 3}
    assert nivel_linea({"tamano": 24.0, "negrita": True}, n) == 1    # MODEL PROFILES
    assert nivel_linea({"tamano": 10.0, "negrita": True}, n) == 3    # Roll To Wound
    assert nivel_linea({"tamano": 9.0, "negrita": True}, n) is None  # Rolls of a Natural 1:
    assert nivel_linea({"tamano": 10.0, "negrita": False}, n) is None
    assert nivel_linea({"tamano": 26.0, "negrita": False}, n) is None  # capitular