"""Tests for stream-encrypted devices."""

import pytest
from homeassistant.components.camera import DOMAIN as CAMERA_DOMAIN, CameraEntityFeature
from homeassistant.components.camera.helper import get_camera_from_entity_id
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.hikvision_next.const import CONF_REMOVE_VERIFICATION_CODE, CONF_STREAM_VERIFICATION_CODE
from tests.conftest import mock_endpoint

ENTITY_ID = "camera.ds_7608nxi_i0_0p_s0000000000ccrrj00000000wcvu_101"


async def setup(hass: HomeAssistant, entry: MockConfigEntry, options: dict | None = None) -> None:
    mock_endpoint("System/Network/EZVIZ", "encrypted")
    if options:
        hass.config_entries.async_update_entry(entry, options=options)
    await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()


@pytest.mark.parametrize("init_integration", [("DS-7608NXI-I2", True)], indirect=True)
async def test_encrypted_without_code(hass: HomeAssistant, init_integration: MockConfigEntry, caplog) -> None:
    """Without the verification code cameras fall back to snapshots."""
    await setup(hass, init_integration)

    device = init_integration.runtime_data
    assert device.capabilities.stream_encryption
    assert device.stream_relay is None
    camera = get_camera_from_entity_id(hass, ENTITY_ID)
    assert camera.supported_features == CameraEntityFeature(0)
    assert "verification code" in caplog.text


@pytest.mark.parametrize("init_integration", [("DS-7608NXI-I2", True)], indirect=True)
async def test_encrypted_with_code(hass: HomeAssistant, init_integration: MockConfigEntry, socket_enabled, caplog) -> None:
    """With the verification code cameras stream through the local relay."""
    await setup(hass, init_integration, {CONF_STREAM_VERIFICATION_CODE: "ABCDEF"})

    device = init_integration.runtime_data
    relay = device.stream_relay
    assert relay is not None
    camera = get_camera_from_entity_id(hass, ENTITY_ID)
    assert camera.supported_features == CameraEntityFeature.STREAM

    url = await camera.stream_source()
    assert url == relay.url("/Streaming/channels/101")
    assert f"@127.0.0.1:{relay.port}/Streaming/channels/101" in url
    assert "u1" not in url and "ABCDEF" not in url
    assert "ABCDEF" not in caplog.text

    await hass.config_entries.async_unload(init_integration.entry_id)
    await hass.async_block_till_done()
    assert device.stream_relay is None


@pytest.mark.parametrize("init_integration", [("DS-7608NXI-I2", True)], indirect=True)
async def test_options_flow(hass: HomeAssistant, init_integration: MockConfigEntry, socket_enabled) -> None:
    """Set, keep, reject and remove the verification code."""
    await setup(hass, init_integration)
    entry = init_integration

    result = await hass.config_entries.options.async_init(entry.entry_id)
    assert result["type"] == FlowResultType.FORM
    result = await hass.config_entries.options.async_configure(result["flow_id"], {CONF_STREAM_VERIFICATION_CODE: "AB CD"})
    assert result["type"] == FlowResultType.FORM
    assert result["errors"] == {CONF_STREAM_VERIFICATION_CODE: "invalid_verification_code"}
    result = await hass.config_entries.options.async_configure(result["flow_id"], {CONF_STREAM_VERIFICATION_CODE: " ABCDEF "})
    assert result["type"] == FlowResultType.CREATE_ENTRY
    await hass.async_block_till_done()
    assert entry.options[CONF_STREAM_VERIFICATION_CODE] == "ABCDEF"
    assert entry.runtime_data.stream_relay is not None

    # an empty field keeps the stored code
    result = await hass.config_entries.options.async_init(entry.entry_id)
    result = await hass.config_entries.options.async_configure(result["flow_id"], {})
    await hass.async_block_till_done()
    assert entry.options[CONF_STREAM_VERIFICATION_CODE] == "ABCDEF"

    result = await hass.config_entries.options.async_init(entry.entry_id)
    result = await hass.config_entries.options.async_configure(result["flow_id"], {CONF_REMOVE_VERIFICATION_CODE: True})
    await hass.async_block_till_done()
    assert CONF_STREAM_VERIFICATION_CODE not in entry.options
    assert entry.runtime_data.stream_relay is None
    assert len(hass.states.async_entity_ids(CAMERA_DOMAIN)) == 3
