# Copyright (c) 2026 Hunter L. Allen
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Decision ids stay unique after a feature branch meets main.

The checkpoint effort table was drafted as D66. Main already uses D66 for
host prefix reuse, so the effort table must land as D69 and every citation
of that table must name D69. Prefix-reuse prose keeps D66.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DECISIONS = ROOT / "docs" / "DECISIONS.md"
ROW = re.compile(r"^\| (D\d+) \|", re.MULTILINE)

# Files whose only decision citation is the checkpoint effort table.
EFFORT_CITATIONS = (
    "crates/sparkflash-api/src/reasoning.rs",
    "crates/sparkflash-model-deepseek-v41/src/encoding/mod.rs",
    "crates/sparkflash-model-deepseek-v41/src/encoding/render.rs",
    "crates/sparkflash-model-deepseek-v41/src/encoding/seam.rs",
    "docs/architecture/07-encoding-protocol.md",
    "docs/build/task30-evidence/tokenizer-parity.json",
)


class DecisionIdTests(unittest.TestCase):
    def test_decision_ids_are_unique_and_effort_table_is_d69(self) -> None:
        text = DECISIONS.read_text(encoding="utf-8")
        self.assertNotIn("<<<<<<<", text)
        ids = ROW.findall(text)
        self.assertEqual(len(ids), len(set(ids)), f"duplicate decision ids: {ids}")
        self.assertIn("D66", ids)
        self.assertIn("D69", ids)
        d66 = _row(text, "D66")
        d69 = _row(text, "D69")
        self.assertIn("prefix", d66.lower())
        self.assertIn("1017", d69)
        self.assertIn("amended by D69", _row(text, "D46"))
        self.assertNotIn("amended by D66", _row(text, "D46"))

    def test_effort_table_citations_name_d69(self) -> None:
        for relative in EFFORT_CITATIONS:
            text = (ROOT / relative).read_text(encoding="utf-8")
            self.assertIn("D69", text, relative)
            self.assertNotIn("D66", text, relative)


def _row(text: str, decision_id: str) -> str:
    for line in text.splitlines():
        if line.startswith(f"| {decision_id} |"):
            return line
    raise AssertionError(f"missing {decision_id}")


if __name__ == "__main__":
    unittest.main()
