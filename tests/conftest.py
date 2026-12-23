import pytest

from trafficiq import network as net
from trafficiq.volume_data import clean_volume, synthetic_volume


@pytest.fixture(scope="session")
def raw_volume():
    return synthetic_volume(weeks=30)


@pytest.fixture(scope="session")
def volume(raw_volume):
    return clean_volume(raw_volume)[0]


@pytest.fixture(scope="session")
def network():
    seg = net.segments()
    obs = net.synthetic_observations(days=21)
    return seg, obs, net.slot_profile(obs)
