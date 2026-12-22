# SPDX-License-Identifier: Apache-2.0
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole

from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake_store import backend as store_backend
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake_store import connector
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake_store.backend import EMooncakeBackend


@pytest.mark.parametrize(
    ("method", "operation", "result"),
    [("put_tensor_single", "put_from", -1), ("get_tensor_single", "get_into", 15)],
)
def test_transfer_error_is_reported(method, operation, result):
    backend = Mock()
    getattr(backend.store, operation).return_value = result
    with patch.object(store_backend, "logger") as logger, pytest.raises(RuntimeError):
        getattr(EMooncakeBackend, method)(backend, "key", 1024, 16)
    logger.error.assert_called_once()


def _config(producer=False, **extra):
    config = Mock()
    config.ec_transfer_config.is_ec_producer = producer
    config.ec_transfer_config.is_ec_consumer = not producer
    config.ec_transfer_config.ec_connector_extra_config = extra
    return config


def test_producer_returns_all_image_positions_without_pixels():
    config = _config(producer=True)
    with (
        patch.object(connector, "EMooncakeBackend"),
        patch.object(connector, "PlaceholderMetadataResolver") as resolver,
    ):
        scheduler = connector.EMoonCakeStoreConnector(config, ECConnectorRole.SCHEDULER)
    resolver.return_value.fields_for.return_value = {"image_grid_thw"}
    image = Mock(identifier="image-key", modality="image")
    image.data.get_data.return_value = {
        "image_grid_thw": torch.tensor([1, 40, 40], device="cpu"),
        "pixel_values": [123],
    }
    request = Mock(mm_features=[image, image])

    assert scheduler.request_finished(request) == (
        False,
        {"image-key": {"modality": "image", "item_indices": [0, 1], "metadata": {"image_grid_thw": [1, 40, 40]}}},
    )
    image.data = None
    assert scheduler.request_finished(Mock(mm_features=[image])) == (
        False,
        {"image-key": {"modality": "image", "item_indices": [0], "metadata": {}}},
    )
    assert scheduler.request_finished(Mock(mm_features=[])) == (False, None)


def test_consumer_skips_producer_metadata():
    config = _config()
    with (
        patch.object(connector, "EMooncakeBackend"),
        patch.object(connector, "PlaceholderMetadataResolver") as resolver,
    ):
        scheduler = connector.EMoonCakeStoreConnector(config, ECConnectorRole.SCHEDULER)
    resolver.assert_not_called()
    assert scheduler.request_finished(Mock(mm_features=[Mock()])) == (False, None)


def test_transfer_success():
    backend = Mock()
    backend.store.put_from.return_value = 0
    backend.store.get_into.return_value = 16
    with patch.object(store_backend, "logger") as logger:
        EMooncakeBackend.put_tensor_single(backend, "key", 1024, 16)
        EMooncakeBackend.get_tensor_single(backend, "key", 1024, 16)
    logger.info.assert_not_called()
    assert logger.debug.call_count == 2
    backend.store.get_into.assert_called_once_with("key", 1024, 16)


@pytest.mark.parametrize("value", [0, -1, True, None, "10", float("nan"), float("inf")])
def test_invalid_wait_timeout_fails_before_store_setup(value):
    with patch.object(connector, "EMooncakeBackend") as backend, pytest.raises(ValueError, match="wait_timeout_s"):
        connector.EMoonCakeStoreConnector(_config(wait_timeout_s=value), ECConnectorRole.SCHEDULER)
    backend.assert_not_called()


@pytest.mark.parametrize("extra, timeout", [({}, 1), ({"wait_timeout_s": 10}, 10), ({"wait_timeout_s": 0.001}, 0.001)])
def test_consumer_wait_timeout(extra, timeout):
    config = _config(**extra)
    config.ec_transfer_config.ec_role = "ec_consumer"
    config.ec_transfer_config.max_workers = 1
    with (
        patch.object(connector, "EMooncakeBackend"),
        patch.object(
            connector.EMoonCakeStoreConnector,
            "aligned_empty_tensor",
            return_value=(torch.empty(1, dtype=torch.bfloat16, device="cpu"), None),
        ),
    ):
        worker = connector.EMoonCakeStoreConnector(config, ECConnectorRole.WORKER)

    metadata = connector.ECExampleConnectorMetadata()
    metadata.add_mm_data(connector.MMMeta.make_meta("image-key", 4))
    worker.bind_connector_metadata(metadata)
    worker.ec_store.exist_single.return_value = False
    with patch.object(connector, "time") as clock:
        clock.monotonic.side_effect = [0, 0, timeout]
        with pytest.raises(TimeoutError, match=f"image-key unavailable after {timeout:g} seconds"):
            worker.start_load_caches({})
        clock.sleep.assert_called_once_with(min(0.005, timeout))


def test_wait_budget_resets_for_each_missing_feature():
    with patch.object(connector, "EMooncakeBackend"):
        consumer = connector.EMoonCakeStoreConnector(_config(wait_timeout_s=10), ECConnectorRole.SCHEDULER)
    consumer.ec_store.exist_single.side_effect = [False, True, False, True, True]
    with patch.object(connector, "time") as clock:
        clock.monotonic.side_effect = [0, 2, 9, 11, 12]
        consumer._wait_for_cache("first")
        consumer._wait_for_cache("second")
        consumer._wait_for_cache("hit")
        assert clock.sleep.call_count == 2
