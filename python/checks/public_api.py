"""Static usage contract, type-checked without loading any model or shared library."""

from typing import assert_type

import numpy as np
from numpy.typing import NDArray

from jepa_pusht.data import ExpertData
from jepa_pusht.format import ByteCounts, CemConfig, JepaFile
from jepa_pusht.integer import IntegerModel, Plan, plan_hash
from jepa_pusht.labels import plan_shards, row_plan
from jepa_pusht.native import NativeModel
from jepa_pusht.provenance import Manifest, Ref, validate_manifest
from jepa_pusht.render import make_env, render_state, to_student


def label_inputs(data: ExpertData, state: NDArray[np.float64]) -> None:
    ep, step = row_plan(data, plan_shards(data)[0])
    assert_type(ep, NDArray[np.int64])
    assert_type(step, NDArray[np.int64])
    env = make_env()
    try:
        assert_type(to_student(render_state(env, state)), NDArray[np.uint8])
    finally:
        env.close()


def replay(file: JepaFile, image: NDArray[np.uint8], run: Manifest) -> str:
    verified = validate_manifest(run)
    assert_type(verified["inputs"], list[Ref])
    assert_type(file.byte_accounting(), ByteCounts)
    reference = IntegerModel(file)
    a = reference.plan(image, image, 0, None)
    assert_type(a, Plan)
    assert_type(a.actions, NDArray[np.int16])
    with NativeModel(file) as model:
        b, env = model.plan(image, image, 0, CemConfig(2, 2, 0))
        assert_type(b, Plan)
        assert_type(env, NDArray[np.float64])
        assert_type(model.rollout(b.imagined[0], b.actions), NDArray[np.int16])
    return plan_hash(a.actions)
