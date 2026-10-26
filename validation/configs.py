"""Read the validation configs in validation/configs/."""
import os

import yaml

VALIDATION_DIR = os.path.dirname(os.path.abspath(__file__))


def load_config(name):
    """Return the config validation/configs/<name>.yaml as a SIMPLE input dictionary.

    File names in the config that start with "inputs/" are relative to the
    validation folder. They are replaced by absolute paths, so that the tests
    can run from any directory.
    """
    with open(os.path.join(VALIDATION_DIR, "configs", name + ".yaml")) as f:
        config = yaml.safe_load(f)
    for key, value in config.items():
        if isinstance(value, str) and value.startswith("inputs/"):
            config[key] = os.path.join(VALIDATION_DIR, value)
    return config
