"""Pure transport-neutral communication records; no logging, learning or runtime access."""
from dataclasses import dataclass,field
from typing import Any,Dict,Optional

@dataclass
class SenderInfo:
    """Represents who a message is from, independent of backend."""
    internal_id: str         # stable ID inside Ina (e.g. "sakura", "ina", "system")
    backend_id: str          # raw ID from backend (e.g. Discord user ID)
    display_name: str        # human readable name
    is_self: bool = False    # True if this is Ina herself
    backend: str = "unknown" # e.g. "discord", "gui", "mercury"


@dataclass
class ChannelInfo:
    """Represents where a message belongs (channel / DM / thread)."""
    internal_id: str         # stable channel ID inside Ina
    backend_id: str          # raw ID from backend
    name: str                # human readable name
    is_private: bool = False
    backend: str = "unknown"


@dataclass
class CommsMessage:
    """Canonical representation of a message flowing through comms_core."""
    id: str
    direction: str           # "inbound" or "outbound"
    backend: str             # source/target backend, e.g. "discord", "gui"
    sender: SenderInfo
    channel: ChannelInfo
    text: str
    created_at: str          # ISO 8601 UTC timestamp
    reply_to_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CommsResponse:
    """
    Standard result from Ina's internal processing.

    text: main reply text to send outward.
    metadata: structured data that backends or logs might care about:
        - emotion_vector
        - energy_state
        - precision_state
        - debug_notes
        - etc.
    """
    text: Optional[str]
    metadata: Dict[str, Any] = field(default_factory=dict)

