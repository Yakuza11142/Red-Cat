theory DeterministicScheduler
  imports Main
begin

definition MAX_SCHED_SLOTS :: nat where "MAX_SCHED_SLOTS = 64"
definition Q16_UNIT :: nat where "Q16_UNIT = 65536"
definition Q16_HALF :: nat where "Q16_HALF = 32768"
definition MAX_AUTH_FAILURES_BEFORE_LOCK :: nat where "MAX_AUTH_FAILURES_BEFORE_LOCK = 16"

datatype slot_state = Idle | Ready | Running | Blocked | Faulted

datatype sched_error =
    InvalidParameter
  | ZeroAuthKey
  | KeyAlreadyProvisioned
  | KeyNotProvisioned
  | AuthMismatch
  | InvalidSlotState
  | SlotOccupied
  | InvariantViolation
  | AuthLocked
  | StaleEpoch

record sched_slot =
  task_id :: nat
  base_prio :: nat
  effective_prio :: nat
  slot_state_val :: slot_state
  wait_ticks :: nat
  remaining_ticks :: nat
  default_ticks :: nat
  fault_code :: nat
  paced_accum_q16 :: nat

definition empty_slot :: sched_slot where
  "empty_slot = \<lparr>
     task_id = 0,
     base_prio = 0,
     effective_prio = 0,
     slot_state_val = Idle,
     wait_ticks = 0,
     remaining_ticks = 0,
     default_ticks = 0,
     fault_code = 0,
     paced_accum_q16 = 0
   \<rparr>"

fun is_runnable :: "slot_state \<Rightarrow> bool" where
  "is_runnable Ready = True"
| "is_runnable Running = True"
| "is_runnable _ = False"

record scheduler_state =
  slots :: "sched_slot list"
  ready_mask :: "bool list"
  cursor :: nat
  current_slot :: "nat option"
  tick_count :: nat
  age_interval_ticks :: nat
  age_ceiling :: nat
  key_provisioned :: bool
  auth_locked :: bool
  key_epoch :: nat
  auth_denials :: nat
  consecutive_auth_failures :: nat
  key_present :: bool

definition scale_ticks_q16 :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "scale_ticks_q16 base_ticks duty_scale_q16 =
     (if base_ticks = 0 \<or> duty_scale_q16 = 0 then 0
      else
        let duty = min duty_scale_q16 Q16_UNIT;
            prod = base_ticks * duty;
            rounded = (prod + Q16_HALF) div Q16_UNIT;
            scaled = min rounded 4294967295
        in if scaled = 0 then 1 else scaled)"

definition count_running :: "sched_slot list \<Rightarrow> nat" where
  "count_running xs = length (filter (\<lambda>s. slot_state_val s = Running) xs)"

definition scheduler_invariant :: "scheduler_state \<Rightarrow> bool" where
  "scheduler_invariant s \<longleftrightarrow>
     cursor s < MAX_SCHED_SLOTS \<and>
     age_interval_ticks s > 0 \<and>
     age_ceiling s > 0 \<and>
     (key_provisioned s \<longrightarrow> key_epoch s > 0 \<and> key_present s) \<and>
     (\<not> key_provisioned s \<longrightarrow> key_epoch s = 0) \<and>
     (auth_locked s \<longrightarrow> consecutive_auth_failures s \<ge> MAX_AUTH_FAILURES_BEFORE_LOCK) \<and>
     length (slots s) = MAX_SCHED_SLOTS \<and>
     length (ready_mask s) = MAX_SCHED_SLOTS \<and>
     (\<forall>i < MAX_SCHED_SLOTS.
        let sl = slots s ! i; b = ready_mask s ! i in
          b = is_runnable (slot_state_val sl) \<and>
          paced_accum_q16 sl < Q16_UNIT \<and>
          (slot_state_val sl = Idle \<longrightarrow> task_id sl = 0 \<and> default_ticks sl = 0) \<and>
          (slot_state_val sl \<noteq> Idle \<longrightarrow> task_id sl \<noteq> 0 \<and> default_ticks sl \<noteq> 0)) \<and>
     (case current_slot s of
        None \<Rightarrow> count_running (slots s) = 0
      | Some i \<Rightarrow> i < MAX_SCHED_SLOTS \<and>
                  slot_state_val (slots s ! i) = Running \<and>
                  count_running (slots s) = 1)"

definition provision_auth_key_with_epoch_model ::
  "scheduler_state \<Rightarrow> bool \<Rightarrow> nat \<Rightarrow> scheduler_state \<times> sched_error option" where
  "provision_auth_key_with_epoch_model s key_nonzero epoch =
     (if epoch = 0 then (s, Some InvalidParameter)
      else if auth_locked s then
        (s\<lparr>auth_locked := True, auth_denials := Suc (auth_denials s)\<rparr>, Some AuthLocked)
      else if \<not> key_nonzero then
        (let fails' = Suc (consecutive_auth_failures s);
             locked' = (MAX_AUTH_FAILURES_BEFORE_LOCK \<le> fails')
         in (s\<lparr>auth_denials := Suc (auth_denials s),
               consecutive_auth_failures := fails',
               auth_locked := locked'\<rparr>,
             Some (if locked' then AuthLocked else ZeroAuthKey)))
      else if key_provisioned s then (s, Some KeyAlreadyProvisioned)
      else
        (s\<lparr>key_provisioned := True,
           auth_locked := False,
           key_epoch := epoch,
           consecutive_auth_failures := 0,
           key_present := True\<rparr>, None))"

lemma auth_lockout_monotonic:
  assumes "auth_locked s"
    and "provision_auth_key_with_epoch_model s k ep = (s', err)"
  shows "auth_locked s'"
  using assms
  by (cases "ep = 0")
     (auto simp: provision_auth_key_with_epoch_model_def split: if_splits)

lemma scale_ticks_q16_zero_duty:
  "scale_ticks_q16 b 0 = 0"
  by (simp add: scale_ticks_q16_def)

lemma scale_ticks_q16_positive:
  assumes "b > 0" "d > 0"
  shows "scale_ticks_q16 b d \<ge> 1"
  using assms
  by (simp add: scale_ticks_q16_def min_def Let_def)

end
