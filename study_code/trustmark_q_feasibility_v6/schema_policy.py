"""We apply the fixed BCH_5 receiving protocol using public decoder outputs."""
BCH_5 = 1


def accept_bch5(accepted, returned_schema):
    if type(accepted) is not bool or type(returned_schema) is not int:
        raise TypeError("The official decoder must return boolean presence and an integer schema.")
    if accepted and returned_schema not in range(4):
        raise ValueError("Unknown schema on an accepted official return.")
    return accepted and returned_schema == BCH_5


def decode_bch5(backend, image, setting):
    """We run the public search once and filter its final return."""
    result = backend.native_decode(image, setting)
    if accept_bch5(result["accepted"], result["schema"]):
        return result
    return {"accepted": False, "payload": "", "schema": -1}
