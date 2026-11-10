"""B1 and B2 of the compiled path (test_batch.check_compiled_is_op_by_op) on
the input dictionaries other than the ten configs: the four input forms of
validation/simple_input_forms.py (functions of z, limit_ngal as a function
and as a table, the cosmology as a dict on a 32 x 24 x 16 grid) and the open
w0waCDM mock of test_cosmology.py. They compile in about 15-27 s each on a
4-core CPU, so they are in the statistical tier, to keep the fast tier's
extra time for the compiled path under 5 minutes (test plan decision 5)."""
import pytest

from validation.tests import test_batch

pytestmark = pytest.mark.statistical


@pytest.mark.parametrize("name", test_batch.FORMS + ["open w0waCDM"])
def test_compiled_is_op_by_op(name):
    test_batch.check_compiled_is_op_by_op(name)
