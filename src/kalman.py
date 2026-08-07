"""Scalar Kalman filter, local-level model.

State model: x_t = x_{t-1} + w_t,  w_t ~ N(0, Q)
Obs model:   y_t = x_t + v_t,      v_t ~ N(0, R)

This is basically an optimal low-pass filter for a random walk buried in
noise. Q/R ratio controls how much we trust new observations vs. the
running estimate - high Q relative to R means "track the data closely",
low Q means "smooth it out hard". Applied to log(price) here since log
price is close enough to a random walk that the model assumptions hold.
"""

import numpy as np


class LocalLevelKalman:
    def __init__(self, process_var: float, obs_var: float):
        self.Q = process_var
        self.R = obs_var

    def filter(self, observations: np.ndarray):
        n = len(observations)
        x_filt = np.zeros(n)
        P_filt = np.zeros(n)
        gains = np.zeros(n)

        # start the estimate at the first observation, wide uncertainty
        x = observations[0]
        P = self.R

        for t in range(n):
            # predict step - local level model means the prediction is just
            # last state, but uncertainty grows by Q
            x_pred = x
            P_pred = P + self.Q

            # update step
            K = P_pred / (P_pred + self.R)
            x = x_pred + K * (observations[t] - x_pred)
            P = (1 - K) * P_pred

            x_filt[t] = x
            P_filt[t] = P
            gains[t] = K

        return x_filt, P_filt, gains
