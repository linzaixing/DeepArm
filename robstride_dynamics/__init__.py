__all__ = ["RobstrideBus", "Motor", "CommunicationType", "ParameterType"]


def __getattr__(name):
    # The arm uses the shared wire layer without loading optional bus libraries.
    if name in ("RobstrideBus", "Motor"):
        from . import bus

        return getattr(bus, name)
    if name in ("CommunicationType", "ParameterType"):
        from . import protocol

        return getattr(protocol, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
