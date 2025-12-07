import numpy as np
from observation.teacher_obs import TeacherObs

class StudentObs(TeacherObs):
    def __call__(self, raw_df, feature_dfs, t, interval, position, target, is_buy, max_step_num, interval_num, action=None, ):
        full_obs=super().__call__(raw_df, feature_dfs, t, interval, position, target, is_buy, max_step_num, interval_num, action, )
        obs=np.asarray(full_obs, dtype=np.float32).copy()
        num_bars=240
        num_channels=6
        raw_flat=obs[: num_bars*num_channels]
        raw_mat=raw_flat.reshape(num_bars, num_channels)
        current_bar=int(np.clip(t, 0, num_bars - 1))
        if current_bar+1<num_bars:
            raw_mat[current_bar+1:, :]=0.0
        obs[: num_bars * num_channels]=raw_mat.reshape(-1)
        return obs
