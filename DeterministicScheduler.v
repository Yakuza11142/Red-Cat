From Stdlib Require Import Arith Bool Lia ZArith NArith.

Definition MAX_SCHED_SLOTS : nat := 64.
Definition Q16_UNIT : nat := 65536.
Definition Q16_HALF : nat := 32768.
Definition MAX_AUTH_FAILURES_BEFORE_LOCK : nat := 16.
Definition U32_MAX_NAT : nat := N.to_nat 4294967295.

Inductive slot_state : Type :=
  | Idle
  | Ready
  | Running
  | Blocked
  | Faulted.

Inductive sched_error : Type :=
  | InvalidParameter
  | ZeroAuthKey
  | KeyAlreadyProvisioned
  | KeyNotProvisioned
  | AuthMismatch
  | InvalidSlotState
  | SlotOccupied
  | InvariantViolation
  | AuthLocked
  | StaleEpoch.

Record sched_slot : Type := {
  task_id : nat;
  base_prio : nat;
  effective_prio : nat;
  state : slot_state;
  wait_ticks : nat;
  remaining_ticks : nat;
  default_ticks : nat;
  fault_code : nat;
  paced_accum_q16 : nat;
}.

Definition empty_slot : sched_slot := {|
  task_id := 0;
  base_prio := 0;
  effective_prio := 0;
  state := Idle;
  wait_ticks := 0;
  remaining_ticks := 0;
  default_ticks := 0;
  fault_code := 0;
  paced_accum_q16 := 0;
|}.

Definition is_runnable (st : slot_state) : bool :=
  match st with
  | Ready | Running => true
  | _ => false
  end.

Definition slot_state_eqb (a b : slot_state) : bool :=
  match a, b with
  | Idle, Idle | Ready, Ready | Running, Running | Blocked, Blocked | Faulted, Faulted => true
  | _, _ => false
  end.

(* Abstract key identity: true iff candidate matches provisioned key *)
Record scheduler_state : Type := {
  slots : list sched_slot;
  ready_mask : list bool; (* length MAX_SCHED_SLOTS *)
  cursor : nat;
  current_slot : option nat;
  tick_count : nat;
  age_interval_ticks : nat;
  age_ceiling : nat;
  key_provisioned : bool;
  auth_locked : bool;
  key_epoch : nat;
  auth_denials : nat;
  consecutive_auth_failures : nat;
  key_present : bool; (* non-zero provisioned key *)
}.

Definition result_t : Type := (scheduler_state * option sched_error)%type.

Definition clamp_to_ceiling (ceiling prio : nat) : nat :=
  if Nat.leb prio ceiling then prio else ceiling.

Definition scale_ticks_q16 (base_ticks duty_scale_q16 : nat) : nat :=
  if (base_ticks =? 0) || (duty_scale_q16 =? 0) then 0
  else
    let duty := if Nat.leb duty_scale_q16 Q16_UNIT then duty_scale_q16 else Q16_UNIT in
    let prod := base_ticks * duty in
    let rounded := (prod + Q16_HALF) / Q16_UNIT in
    let scaled := if Nat.leb rounded U32_MAX_NAT then rounded else U32_MAX_NAT in
    if scaled =? 0 then 1 else scaled.

Definition nth_slot (ls : list sched_slot) (i : nat) : sched_slot :=
  nth i ls empty_slot.

Definition nth_bit (bs : list bool) (i : nat) : bool :=
  nth i bs false.

Definition replace_slot (ls : list sched_slot) (i : nat) (v : sched_slot) : list sched_slot :=
  firstn i ls ++ (v :: skipn (S i) ls).

Definition replace_bit (bs : list bool) (i : nat) (v : bool) : list bool :=
  firstn i bs ++ (v :: skipn (S i) bs).

Definition count_running (ls : list sched_slot) : nat :=
  length (filter (fun s => slot_state_eqb (state s) Running) ls).

Definition all_slots_valid (s : scheduler_state) : Prop :=
  length (slots s) = MAX_SCHED_SLOTS /\
  length (ready_mask s) = MAX_SCHED_SLOTS /\
  forall i, i < MAX_SCHED_SLOTS ->
    let sl := nth_slot (slots s) i in
    let bit := nth_bit (ready_mask s) i in
    bit = is_runnable (state sl) /\
    paced_accum_q16 sl < Q16_UNIT /\
    (state sl = Idle -> task_id sl = 0 /\ default_ticks sl = 0) /\
    (state sl <> Idle -> task_id sl <> 0 /\ default_ticks sl <> 0).

Definition current_slot_valid (s : scheduler_state) : Prop :=
  match current_slot s with
  | None => count_running (slots s) = 0
  | Some i =>
      i < MAX_SCHED_SLOTS /\
      state (nth_slot (slots s) i) = Running /\
      count_running (slots s) = 1
  end.

Definition scheduler_invariant (s : scheduler_state) : Prop :=
  cursor s < MAX_SCHED_SLOTS /\
  age_interval_ticks s > 0 /\
  age_ceiling s > 0 /\
  (key_provisioned s = true -> key_epoch s > 0 /\ key_present s = true) /\
  (key_provisioned s = false -> key_epoch s = 0) /\
  (auth_locked s = true -> consecutive_auth_failures s >= MAX_AUTH_FAILURES_BEFORE_LOCK) /\
  all_slots_valid s /\
  current_slot_valid s.

(* Auth failure transition (mirrors record_auth_failure) *)
Definition record_auth_failure_state (s : scheduler_state) (err : sched_error)
  : scheduler_state * sched_error :=
  let denials' := S (auth_denials s) in
  let fails' := S (consecutive_auth_failures s) in
  let locked' := Nat.leb MAX_AUTH_FAILURES_BEFORE_LOCK fails' in
  let err' := if locked' then AuthLocked else err in
  ({|
     slots := slots s;
     ready_mask := ready_mask s;
     cursor := cursor s;
     current_slot := current_slot s;
     tick_count := tick_count s;
     age_interval_ticks := age_interval_ticks s;
     age_ceiling := age_ceiling s;
     key_provisioned := key_provisioned s;
     auth_locked := locked';
     key_epoch := key_epoch s;
     auth_denials := denials';
     consecutive_auth_failures := fails';
     key_present := key_present s;
   |}, err').

(* Provisioning with epoch *)
Definition provision_auth_key_with_epoch_model
  (s : scheduler_state) (key_nonzero : bool) (epoch : nat)
  : result_t :=
  if epoch =? 0 then (s, Some InvalidParameter)
  else if auth_locked s then
    ({|
       slots := slots s;
       ready_mask := ready_mask s;
       cursor := cursor s;
       current_slot := current_slot s;
       tick_count := tick_count s;
       age_interval_ticks := age_interval_ticks s;
       age_ceiling := age_ceiling s;
       key_provisioned := key_provisioned s;
       auth_locked := true;
       key_epoch := key_epoch s;
       auth_denials := S (auth_denials s);
       consecutive_auth_failures := consecutive_auth_failures s;
       key_present := key_present s;
     |}, Some AuthLocked)
  else if negb key_nonzero then
    let (s', e) := record_auth_failure_state s ZeroAuthKey in (s', Some e)
  else if key_provisioned s then (s, Some KeyAlreadyProvisioned)
  else
    ({|
       slots := slots s;
       ready_mask := ready_mask s;
       cursor := cursor s;
       current_slot := current_slot s;
       tick_count := tick_count s;
       age_interval_ticks := age_interval_ticks s;
       age_ceiling := age_ceiling s;
       key_provisioned := true;
       auth_locked := false;
       key_epoch := epoch;
       auth_denials := auth_denials s;
       consecutive_auth_failures := 0;
       key_present := true;
     |}, None).

(* Theorem 1: Lockout is monotonic (once locked, stays locked) *)
Theorem auth_lockout_monotonic :
  forall s key_nonzero epoch s' err,
    auth_locked s = true ->
    provision_auth_key_with_epoch_model s key_nonzero epoch = (s', err) ->
    auth_locked s' = true.
Proof.
  intros s key_nonzero epoch s' err Hlock Hcall.
  unfold provision_auth_key_with_epoch_model in Hcall.
  destruct (epoch =? 0).
  - inversion Hcall; subst; exact Hlock.
  - rewrite Hlock in Hcall.
    inversion Hcall; subst; reflexivity.
Qed.

(* Theorem 2: Zero duty scaling is zero *)
Lemma scale_ticks_q16_zero_duty : forall base, scale_ticks_q16 base 0 = 0.
Proof.
  intros base. unfold scale_ticks_q16.
  destruct (base =? 0); reflexivity.
Qed.

(* Theorem 3: Non-zero base and duty yield positive ticks *)
Lemma scale_ticks_q16_positive :
  forall base duty,
    base <> 0 -> duty <> 0 -> scale_ticks_q16 base duty >= 1.
Proof.
  intros base duty Hb Hd.
  unfold scale_ticks_q16.
  apply Nat.eqb_neq in Hb. apply Nat.eqb_neq in Hd.
  rewrite Hb, Hd. simpl.
  destruct (Nat.leb duty Q16_UNIT);
    destruct (Nat.leb ((base * _) / Q16_UNIT) U32_MAX_NAT);
    destruct (Nat.eqb _ 0) eqn:Z;
    try (apply Nat.eqb_eq in Z; rewrite Z);
    lia.
Qed.
