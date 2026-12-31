# Copyright 2020 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""tests.test_deluca"""
import numpy as np

from deluca import __version__
from deluca.utils import Random


def test_version():
    assert __version__ > "0.0.0"


def test_save_load_preserves_random_stream(tmp_path):
    random = Random(19)
    random.rng.normal(size=10)
    checkpoint = tmp_path / "checkpoint" / "stream.pkl"
    random.save(checkpoint)
    restored = Random.load(checkpoint)
    assert restored.name == "Random"
    np.testing.assert_array_equal(random.rng.normal(size=5), restored.rng.normal(size=5))
