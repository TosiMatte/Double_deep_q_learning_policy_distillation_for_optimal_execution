import numpy as np
from observation.obs_rule import RuleObs

class TeacherObs(RuleObs):
    def __init__(self, config):
        super().__init__(config)
        self.private_states=[]
    def get_obs(self, raw_df, feature_dfs, t, interval, position, target, is_buy, max_step_num, interval_num, *args, **kargs, ):
        raw_full=feature_dfs[0]
        assert raw_full.ndim==1 and raw_full.shape[0]==180, f"Expected flat (180,) raw features, got {raw_full.shape}"
        raw_1seg=raw_full.reshape(30, 6)
        raw_segments=np.repeat(raw_1seg[None, :, :], 8, axis=0)
        public_state=raw_segments.reshape(-1)
        if t==-1:
            self.private_states=[]
        private_state=np.array([position/target, (t+1)/max_step_num])
        self.private_states.append(private_state)
        flat_priv=np.concatenate(self.private_states)
        remaining=2*(interval_num+1-len(self.private_states))
        if remaining>0:
            flat_priv=np.concatenate((flat_priv, [0.0]*remaining))
        seqlen=np.array([interval], dtype=np.float32)
        obs=np.concatenate((public_state, flat_priv, seqlen))
        return obs

class RuleTeacher(RuleObs):
    def get_obs(self, raw_df, feature_dfs, t, interval, position, target, is_buy, max_step_num, interval_num, *args, **kargs, ):
        public_state=feature_dfs[0].reshape(-1)[: 6*240]
        private_state=np.array([position/target, (t+1)/max_step_num])
        teacher_action=self.get_feature_res(feature_dfs, t, interval)[-self.features[1]["size"]:]
        if t==-1:
            self.private_states=[]
        self.private_states.append(private_state)
        flat_priv=np.concatenate(self.private_states)
        flat_priv=np.concatenate((flat_priv, [0.0]*2*(interval_num+1-len(self.private_states))))
        seqlen=np.array([interval])
        return np.concatenate((teacher_action, public_state, flat_priv, seqlen))