"""Minimal name->class registry, mirroring AffectGPT's registry pattern.

AffectGPT registers encoders with decorators such as
``@registry.register_visual_encoder("CLIP_VIT_LARGE")``. We keep the same idea
so a new encoder can be swapped purely from config by name.
"""


class _Registry:
    def __init__(self):
        self._mapping = {
            "visual_encoder": {},
            "acoustic_encoder": {},
            "face_encoder": {},
            "text_encoder": {},
        }

    def _register(self, group, name):
        def wrap(cls):
            if name in self._mapping[group]:
                raise KeyError(f"{name!r} already registered under {group!r}")
            self._mapping[group][name] = cls
            return cls
        return wrap

    def register_visual_encoder(self, name):
        return self._register("visual_encoder", name)

    def register_acoustic_encoder(self, name):
        return self._register("acoustic_encoder", name)

    def register_face_encoder(self, name):
        return self._register("face_encoder", name)

    def register_text_encoder(self, name):
        return self._register("text_encoder", name)

    def get(self, group, name):
        try:
            return self._mapping[group][name]
        except KeyError:
            available = list(self._mapping.get(group, {}))
            raise KeyError(
                f"No {group} named {name!r}. Available: {available}"
            )


registry = _Registry()
