"""AC-referred four-leg shunt port with autonomous, same-bus PV on its DC link."""

import numpy as np


class SharedPVPort:
    def __init__(self, model, spec):
        self.sites = np.array(
            [model.site_names.index("transformer." + name) for name in spec["sites"]]
        )
        if len(set(self.sites)) != len(self.sites) or set(self.sites).intersection(
            model.delta_sites
        ):
            raise ValueError("Shared four-leg PV ports require grounded-wye stations")
        self.pv_phase_kw = spec["pv_kwp_per_site"] / 3
        self.neutral_ratio = spec["neutral_to_phase_current_rating"]
        if self.neutral_ratio <= 0 or spec["line_line_v"] <= 0:
            raise ValueError("Shared port current and voltage ratings must be positive")
        phase_voltage = spec["line_line_v"] / np.sqrt(3)
        self.phase_rating_a = 1000 * model.port[self.sites, 0] / phase_voltage
        # Only the high-PV scenario has these three co-located arrays. Identify
        # phases by bus IDs, not by assuming HPT and weather channel order match.
        high_nodes = list(model.scenarios["high"][0])
        self.channels = np.array(
            [
                [high_nodes.index(node) for node in model.secondary[site]]
                for site in self.sites
            ]
        )
        full_kw = np.repeat([pv["kva"] / 3 for pv in model.cfg["high_pv"]], 3)
        self.fraction = self.pv_phase_kw / full_kw[self.channels]
        if not np.all((self.fraction > 0) & (self.fraction <= 1)):
            raise ValueError("PV retrofit exceeds the original array nameplate")

    def allocate(self, nominal, actual):
        """Return external AC generation and DC power at each retrofitted phase.

        First dimension is the PV node; a trailing batch axis is optional.
        AC generation retains its existing voltage response. The DC/DC output
        follows irradiance up to its nameplate, with no dispatchable curtailment.
        """
        share = self.fraction if actual.ndim == 1 else self.fraction[..., None]
        before_clip = nominal[self.channels] * share
        dc = np.minimum(before_clip, self.pv_phase_kw)
        external = actual.copy()
        external[self.channels] *= 1 - share
        return external, dc, before_clip - dc

    def utilization(self, kva_util, current):
        """Fold shared neutral limit into the existing shunt rows; retain leg detail."""
        leg = current[self.sites]
        rating = self.phase_rating_a.reshape((-1,) + (1,) * (leg.ndim - 1))
        phase = abs(leg) / rating
        neutral = abs(leg.sum(axis=1, keepdims=True)) / (rating * self.neutral_ratio)
        combined = kva_util.copy()
        combined[1, self.sites] = np.maximum(
            combined[1, self.sites], np.maximum(phase, neutral)
        )
        return combined, phase, neutral[:, 0]
