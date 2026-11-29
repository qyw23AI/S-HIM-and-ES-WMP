"""Recursive nested-class configuration container isolating mutable attributes per instance.

--- [教学导读] ---
解决原版 `legged_gym` 类属性全局共享污染 Bug：实例化时将所有嵌套子类深拷贝为实例自有对象，任意修改单次实验的 `cfg.terrain` 绝不会污染下一次调用。
"""

from copy import deepcopy
from inspect import isclass


class BaseConfig:
    """Instantiate inherited configuration sections recursively."""

    def __init__(self):
        self.init_member_classes(self)

    @staticmethod
    def init_member_classes(obj):
        for name in dir(obj):
            if name == "__class__":
                continue
            value = getattr(obj, name)
            if isclass(value):
                section = value()
                setattr(obj, name, section)
                BaseConfig.init_member_classes(section)
            elif not name.startswith("__") and not callable(value):
                # deepcopy(instance) alone would leave mutable class defaults shared.
                setattr(obj, name, deepcopy(value))
