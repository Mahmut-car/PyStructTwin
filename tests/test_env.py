def test_core_libraries_import():
    import numpy as np
    import scipy
    import torch
    import streamlit
    import openseespy.opensees as ops

    assert np.__version__ is not None
    assert scipy.__version__ is not None
    assert torch.__version__ is not None
    assert streamlit.__version__ is not None

    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 3)
    ops.node(1, 0.0, 0.0)
    assert ops.nodeCoord(1) == [0.0, 0.0]
    ops.wipe()
