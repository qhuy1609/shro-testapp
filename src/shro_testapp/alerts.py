from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)


class MqttPublisher:
    def __init__(self, config: dict):
        self.enabled = bool(config.get("enabled", False))
        self.topic = str(config.get("topic", "shro-testapp/demo"))
        self.client = None
        if not self.enabled:
            return

        try:
            import paho.mqtt.client as mqtt
        except ImportError:
            logger.warning("paho-mqtt not installed; MQTT alerting disabled")
            self.enabled = False
            return

        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        username = str(config.get("username", ""))
        password = str(config.get("password", ""))
        if username:
            self.client.username_pw_set(username, password)
        if bool(config.get("tls", False)):
            self.client.tls_set()
        try:
            self.client.connect(str(config.get("host")), int(config.get("port", 1883)), 30)
            self.client.loop_start()
        except Exception:
            logger.exception("MQTT connection failed; local alerts remain active")
            self.enabled = False

    def publish(self, payload: dict) -> bool:
        if not self.enabled or self.client is None:
            return False
        message = dict(payload)
        message["sent_at"] = datetime.now(timezone.utc).isoformat()
        try:
            info = self.client.publish(self.topic, json.dumps(message), qos=1, retain=False)
            return info.rc == 0
        except Exception:
            logger.exception("MQTT publish failed")
            return False

    def close(self) -> None:
        if self.client is not None:
            self.client.loop_stop()
            self.client.disconnect()
