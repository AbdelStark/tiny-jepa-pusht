"""The implementation bytes identify cached teacher labels. See labels.settings."""

from typing import Protocol

import numpy as np
import pymunk
from numpy.typing import NDArray

class _Renderer(Protocol):
    agent: pymunk.Body
    block: pymunk.Body
    space: pymunk.Space

    def close(self) -> None: ...
    def render(self) -> NDArray[np.uint8]: ...

def make_env() -> _Renderer: ...
def render_state(
    env: _Renderer, state: NDArray[np.float32] | NDArray[np.float64]
) -> NDArray[np.uint8]: ...
def to_student(frame: NDArray[np.uint8], size: int = ...) -> NDArray[np.uint8]: ...
