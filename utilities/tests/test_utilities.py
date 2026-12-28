"""Checks for utilities/textinput.py. Run from this folder: python -m unittest discover -s tests -v"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from textinput import InputError, Param, read_parameters, read_table, write_table  # noqa: E402


class TextInput(unittest.TestCase):
    def test_parameters_and_messages(self):
        d = Path(tempfile.mkdtemp())
        spec = {"a": Param("a value", min=0), "b": Param("optional", 2.0), "s": Param("text", "x", kind=str)}
        (d / "ok.txt").write_text("a = 1.5   # comment\nb =\n")
        self.assertEqual(read_parameters(d / "ok.txt", spec), {"a": 1.5, "b": 2.0, "s": "x"})
        (d / "typo.txt").write_text("A = 1\n")
        with self.assertRaisesRegex(InputError, "Did you mean 'a'"):
            read_parameters(d / "typo.txt", spec)
        (d / "neg.txt").write_text("a = -1\n")
        with self.assertRaisesRegex(InputError, "below the minimum"):
            read_parameters(d / "neg.txt", spec)

    def test_table_round_trip(self):
        d = Path(tempfile.mkdtemp())
        write_table(d / "t.txt", {"t_hr": [0.5, 1.0], "p_psia": [3000.0, 2950.5]})
        t = read_table(d / "t.txt", ["t_hr", "p_psia"])
        np.testing.assert_allclose(t["p_psia"], [3000.0, 2950.5])


if __name__ == "__main__":
    unittest.main()
