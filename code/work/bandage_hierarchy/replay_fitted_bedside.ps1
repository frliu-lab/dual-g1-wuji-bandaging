[CmdletBinding(PositionalBinding=$false)]
param([switch]$ReleaseSpare, [switch]$UnloadTerminal, [switch]$StationaryCarrier, [switch]$AxialMount, [switch]$CarryPatch, [switch]$ClearMount, [switch]$FaceGrip, [switch]$ContactPivot, [switch]$PinApproach, [switch]$TrackedPinch, [switch]$TraceUnthread, [switch]$SharePinLoad, [switch]$RelievedSeat, [switch]$QualifyPinch, [switch]$TabSaddle, [switch]$SwivelEyelet, [switch]$OutboardEyelet, [switch]$InspectPin, [switch]$BearingPin, [switch]$HoldAperture, [switch]$GuidedPin, [switch]$PullLip, [switch]$SupportVelocity, [switch]$LevelEyelet, [switch]$UnloadPin, [switch]$CarryVelocity, [switch]$ExtractEyelet, [switch]$ParkingEyelet, [switch]$ClearPinchPads, [switch]$BackingCradle, [switch]$PivotPeel, [switch]$SeparateDigits, [switch]$TransportPads, [switch]$MiddleDamping, [switch]$WebTakeup, [switch]$PreplanGrasp, [switch]$MaterialEntry, [switch]$ImplicitDynamics, [switch]$ArmBraking, [switch]$CaptureBalance, [switch]$AnkleBalance, [int]$PickupLaneMm, [switch]$BearingStop, [switch]$ServoFeedback, [switch]$AdaptiveFace, [switch]$SlipAdmittance, [switch]$YieldMiddle, [switch]$LiftReference, [switch]$SeatedLift, [switch]$BilateralMiddle, [switch]$TensionLift, [switch]$MiddleClearance, [switch]$SupportContinuity, [switch]$OutsideTab, [switch]$PivotReceiver, [switch]$EntryArmIK, [string]$EntrySnapshot, [switch]$ProtectedEntry, [switch]$SweepWrist, [switch]$FollowSkinLoad, [switch]$PlannedPatches, [switch]$RefitEntry, [switch]$PalmContactServo, [switch]$PalmUnderArm, [switch]$BridgeSupport, [switch]$SharedSupportLoad, [switch]$UndersideSupport, [switch]$PressureInterlock, [switch]$JawBraking, [switch]$SampledHands, [switch]$ThumbBraking, [switch]$LiveSupportPatches, [switch]$QuarterStep, [switch]$SupportDuringLift, [switch]$PeelToEdge, [switch]$LiftClearWeb, [switch]$PeelForce, [switch]$GuardPressFinger, [switch]$CapturePinch, [double]$PalmStopGapMm, [switch]$FeedWrench, [double]$WristCompliance, [int]$GripInsertMm, [int]$TorsionRadiusMm, [double]$PatchWrenchScale, [switch]$ThumbNotch, [switch]$HalfStep, [int]$TrayDepthMm, [switch]$GuideEndEntry, [switch]$LiftStance, [switch]$ClearLeadTransfer, [int]$FixedReliefMm, [switch]$FixtureGuard, [switch]$UnloadTray, [switch]$LoadedEntry, [switch]$ContactCarry, [int]$RailSetbackMm, [switch]$MeteredPickup, [int]$RearSpanMm, [Nullable[double]]$EntryOffsetMm, [switch]$ShoulderSpace, [switch]$ClearSnapshot, [switch]$TabDetent, [switch]$WebDetent, [switch]$OpenSide, [int]$OverhangMm, [switch]$BalancedStart, [switch]$DockedPickup, [switch]$CatchPocket, [switch]$QuietOffer, [switch]$OutletTray, [int]$KnuckleRollDeg, [switch]$OpposedAxis, [int]$ParkArmMm, [switch]$FrictionPinch, [int]$StagedStandoffMm, [switch]$SettlePinch, [switch]$LipQP, [switch]$CenterPinch, [switch]$ThinJaw, [switch]$ReseatTail, [switch]$TransportHold, [switch]$PredictiveLipGuard, [switch]$LoadPacedPeel, [int]$FixedUpstream, [switch]$LandingShelf, [switch]$PeelPickup, [switch]$WaitOutside, [int]$RadialEntryMm, [double]$PinchForceN, [switch]$RolledEdge, [switch]$FollowPickup, [switch]$PatchLift, [switch]$TrackTailFrame, [int]$GuideRow, [switch]$SlottedTray, [switch]$DrumGuard, [switch]$SurfaceLift, [switch]$ParkIndex, [int]$GuideCutbackMm, [switch]$EarlyIndexGuard, [switch]$ContactLift, [switch]$RetainPreload, [switch]$FoldedTab, [int]$IndexEdge, [switch]$RecordDemo, [switch]$NearWound, [switch]$GuardPinky, [switch]$YieldCarrier, [switch]$SplitFeed, [switch]$PressureFirst, [switch]$SideEntry, [switch]$HardwareForce, [string]$HandoffSnapshot, [switch]$SurfaceLock, [switch]$StrictScreen, [switch]$OpenTab, [switch]$SnapshotOnly, [switch]$FingerReflex, [switch]$ContactPath, [int]$ParkGapMm, [switch]$SeatedSequence, [switch]$SpindleSupport, [switch]$Separated, [double]$AuditedRadius, [switch]$ContactClock, [double]$SeatMm=2, [switch]$PickupRest, [switch]$RelativeGrasp, [switch]$LoadShare, [switch]$Tripod, [switch]$AttitudeHold, [switch]$PalmRest, [switch]$BalanceFeed, [switch]$AssemblyLoad, [switch]$FaceTab, [double]$ContactServo, [switch]$MarkedPress, [int]$HangAngle, [switch]$SupportCradle, [switch]$CupSupport, [string]$PinchSnapshot, [Nullable[double]]$PregraspSnapshotS, [switch]$ParkAtHandle, [switch]$NarrowGuide, [switch]$GuideClearance, [switch]$EntryClearance, [string]$PlannedEntry, [switch]$PlannedEntryForce, [switch]$PlannedTipServo, [switch]$SteadyOffer, [switch]$CarrierCom, [switch]$PhaseBalance, [switch]$EdgeTray, [switch]$ParkSpare, [switch]$PlantCarrier, [switch]$OrientTab, [switch]$StraddleTab, [switch]$RepairPinch, [switch]$GuardReceiver, [switch]$InnerClip, [double]$SupportHoldN, [Nullable[int]]$BedsideYaw, [switch]$DrumFlanges, [switch]$LiftTail, [switch]$LiftGrip, [switch]$SupportServo, [switch]$BackupFinger, [switch]$DigitalOpen, [switch]$SupportBalance, [int]$SupportDropMm, [switch]$PinchClearance, [int]$TabOffsetMm, [int]$LeadRows, [switch]$GuideChannel, [switch]$FreeTail, [switch]$SeatSupport, [int]$ThumbCradle, [switch]$WaitPress, [switch]$ElbowBolster, [int]$TubeWallMm, [switch]$MiddleRest, [ValidateSet("0.5","0.8","1")][string]$Counterbalance)
$ErrorActionPreference = 'Stop'
Push-Location (Resolve-Path (Join-Path $PSScriptRoot '../..'))
try {
    $env:OPENBLAS_NUM_THREADS = '1'
    $env:OMP_NUM_THREADS = '1'
    $d = 'outputs/wuji_multiagent/bandage_v0'
    $p = (Get-ChildItem "$d/*plus75_margin3_self_bounded.json" | Select-Object -First 1).FullName
    if (-not $p) { throw 'Missing registered pickup trajectory' }
    $flags = @(
        '--registered'
        '--contact-grasp'
        '--support-feedback'
        '--pickup-delivery-seed'
        '--pickup-elbow'
        '--delivery-standoff-m'
        '.035'
        '--probe-dressing-delivery'
        "$d/dressing_wound_placement_screen_0m_pickup_elbow_park35_refined.json"
        '--wbc-delivery'
        '--dressing-tactile-feedback'
        '--wrist-grip-bank'
        "$d/moving_wrist_opposed_grip_face_dynamic_flat.json"
        '--blend-grip-torque'
        '--carrier-checkpoint'
        '--flat-carrier'
        "$d/moving_wrist_opposed_grip_face_dynamic_flat.json"
        '--plain-dressing'
        '--dedicated-hand-servos'
        '--patch-offset-mm'
        '20'
        '--seat-patch'
        '--transfer-to-press'
        '--pressure-servo'
        '--observe-press-s'
        '8'
        '--raise-carrier-mm'
        '35'
        '--lp-recovery'
        '--finger-seats-mm'
        "$SeatMm"
        '--handle-impedance' 
        '.999'
        '--park-on-press'
        '--retain-press'
        '--skin-wbc'
        '--loaded-roll'
        '--guide-tail'
        '--stage-receiver'
        '--register-receiver'
        '--approach-mm'
        '30'
        '--bedside'
        '--swept-bedside'
        '--clearance-wbc'
        '--support-follow'
        '--wound-guide'
        '--predict-lead'
        '--present-lead'
        '--bedside-wrap'
        '--catch-tray'
        '--pull-tab'
        '--tail-force-follow'
        '--edge-pinch'
        '--seated-follow'
        '--pinch-handoff'
        '--paced-transport'
        '--transport-together'
        '--plan-transfer'
        '--choose-seam'
        '--precut-finish'
        '--dress-fit'
    )
    if ($Counterbalance) { $flags += "--balance-fraction", $Counterbalance }
    if ($MiddleRest) { $flags += "--middle-rest" }
    if ($TubeWallMm) { $flags += "--tube-wall-mm", "$TubeWallMm" }
    if ($ElbowBolster) { $flags += "--elbow-bolster" }
    if ($WaitPress) { $flags += "--sync-receiver" }
    if ($ThumbCradle) { $flags += "--seat-support", "--thumb-cradle", "$ThumbCradle" }
    if ($SeatSupport) { $flags += "--seat-support" }
    if ($GuideChannel) { $flags += "--guide-channel", "--feed-guide" }
    if ($LeadRows) { $flags += "--lead-rows", "$LeadRows" }
    if ($TabOffsetMm) { $flags += "--tab-offset-mm", "$TabOffsetMm" }
    if ($FreeTail) { $flags = @($flags | Where-Object { $_ -ne "--catch-tray" }) }
    if ($PinchClearance) { $flags += "--pinch-clearance" }
    if ($SupportDropMm) { $flags += "--support-drop-mm", "$SupportDropMm" }
    if ($SupportBalance) { $flags += "--support-balance", "--ankle-damping" }
    if ($DigitalOpen) { $flags += "--digital-pregrasp" }
    if ($BackupFinger) { $flags += "--backup-finger", "--cup-support" }
    if ($SupportServo) { $flags += "--support-servo", "--cup-support" }
    if ($LiftGrip) { $flags += "--lift-tail", "--lift-grip" }
    if ($LiftTail) { $flags += "--lift-tail" }
    if ($DrumFlanges) { $flags += "--drum-flanges" }
    if ($null -ne $BedsideYaw) { $flags += "--bedside-yaw", "$BedsideYaw" }
    if ($SupportHoldN) { $flags += "--support-hold-n", "$SupportHoldN" }
    if ($InnerClip) { $flags += "--inner-clip" }
    if ($GuardReceiver) { $flags += "--tuck-receiver", "--receiver-clearance" }
    if ($ParkIndex) { $flags += "--park-index" }
    if ($LipQP) { $flags += "--lip-qp" }
    if ($StagedStandoffMm) { $flags += "--staged-standoff-mm", "$StagedStandoffMm" }
    if ($FrictionPinch) { $flags += "--friction-pinch" }
    if ($ParkArmMm) { $flags += "--park-arm-mm", "$ParkArmMm" }
    if ($OpposedAxis) { $flags += "--opposed-axis" }
    if ($KnuckleRollDeg) { $flags += "--knuckle-roll-deg", "$KnuckleRollDeg" }
    if ($OutletTray) { $flags += "--outlet-tray" }
    if ($QuietOffer) { $flags += "--quiet-offer" }
    if ($CatchPocket) { $flags += "--catch-pocket" }
    if ($DockedPickup) { $flags += "--docked-pickup", "--pickup-rest" }
    if ($BalancedStart) { $flags += "--balanced-start" }
    if ($OverhangMm) { $flags += "--overhang-mm", "$OverhangMm" }
    if ($OpenSide) { $flags += "--open-side" }
    if ($TabDetent) { $flags += "--tab-detent" }
    if ($RailSetbackMm) { $flags += "--rail-setback-mm", "$RailSetbackMm" }
    if ($LoadedEntry) { $flags += "--loaded-entry" }
    if ($FixedReliefMm) { $flags += "--fixed-relief-mm", "$FixedReliefMm" }
    if ($FixtureGuard) { $flags += "--fixture-guard" }
    if ($ClearLeadTransfer) { $flags += "--clear-lead-transfer" }
    if ($GuideEndEntry) { $flags += "--guide-end-entry" }
    if ($WristCompliance) { $flags += "--wrist-compliance", "$WristCompliance" }
    if ($FollowSkinLoad) { $flags += "--follow-skin-load" }
    if ($PlannedPatches) { $flags += "--planned-patches" }
    if ($RefitEntry) { $flags += "--refit-entry" }
    if ($PalmContactServo) { $flags += "--palm-contact-servo" }
    if ($PalmUnderArm) { $flags += "--palm-under-arm","--seat-support","--underside-support" }
    if ($BridgeSupport) { $flags += "--bridge-support" }
    if ($SharedSupportLoad) { $flags += "--shared-support-load" }
    if ($UndersideSupport) { $flags += "--seat-support", "--underside-support" }
    if ($PressureInterlock) { $flags += "--pressure-interlock" }
    if ($JawBraking) { $flags += "--jaw-braking" }
    if ($SampledHands) { $flags += "--sampled-hands" }
    if ($ThumbBraking) { $flags += "--thumb-braking" }
    if ($LiveSupportPatches) { $flags += "--live-support-patches" }
    if ($QuarterStep) { $flags += "--quarter-step" }
    if ($SupportDuringLift) { $flags += "--support-during-lift" }
    if ($PeelToEdge) { $flags += "--peel-to-edge", "--lift-clear-web" }
    if ($LiftClearWeb) { $flags += "--lift-clear-web" }
    if ($PeelForce) { $flags += "--peel-force" }
    if ($LiftReference) { $flags += "--lift-reference" }
    if ($ServoFeedback) { $flags += "--servo-feedback" }
    if ($AdaptiveFace) { $flags += "--adaptive-face" }
    if ($SlipAdmittance) { $flags += "--slip-admittance" }
    if ($YieldMiddle) { $flags += "--yield-middle" }
    if ($ReleaseSpare) { $flags += "--release-spare" }
    if ($UnloadTerminal) { $flags += "--unload-terminal" }
    if ($StationaryCarrier) { $flags += "--stationary-carrier" }
    if ($AxialMount) { $flags += "--axial-mount" }
    if ($CarryPatch) { $flags += "--carry-patch" }
    if ($ClearMount) { $flags += "--clear-mount" }
    if ($FaceGrip) { $flags += "--face-grip" }
    if ($ContactPivot) { $flags += "--contact-pivot" }
    if ($PinApproach) { $flags += "--pin-approach" }
    if ($TrackedPinch) { $flags += "--tracked-pinch" }
    if ($TraceUnthread) { $flags += "--trace-unthread" }
    if ($SharePinLoad) { $flags += "--share-pin-load" }
    if ($RelievedSeat) { $flags += "--relieved-seat" }
    if ($QualifyPinch) { $flags += "--qualify-pinch" }
    if ($TabSaddle) { $flags += "--tab-saddle" }
    if ($SwivelEyelet) { $flags += "--swivel-eyelet" }
    if ($OutboardEyelet) { $flags += "--outboard-eyelet" }
    if ($InspectPin) { $flags += "--inspect-pin" }
    if ($BearingPin) { $flags += "--bearing-pin" }
    if ($HoldAperture) { $flags += "--hold-aperture" }
    if ($GuidedPin) { $flags += "--guided-pin" }
    if ($PullLip) { $flags += "--pull-lip" }
    if ($SupportVelocity) { $flags += "--support-velocity" }
    if ($LevelEyelet) { $flags += "--level-eyelet" }
    if ($UnloadPin) { $flags += "--unload-pin" }
    if ($CarryVelocity) { $flags += "--carry-velocity" }
    if ($ExtractEyelet) { $flags += "--extract-eyelet" }
    if ($ParkingEyelet) { $flags += "--parking-eyelet" }
    if ($ClearPinchPads) { $flags += "--clear-pinch-pads" }
    if ($BackingCradle) { $flags += "--backing-cradle" }
    if ($PivotPeel) { $flags += "--pivot-peel" }
    if ($SeparateDigits) { $flags += "--separate-digits" }
    if ($TransportPads) { $flags += "--transport-pads" }
    if ($MiddleDamping) { $flags += "--middle-damping" }
    if ($WebTakeup) { $flags += "--web-takeup" }
    if ($PreplanGrasp) { $flags += "--preplan-grasp" }
    if ($MaterialEntry) { $flags += "--material-entry" }
    if ($ImplicitDynamics) { $flags += "--implicit-dynamics" }
    if ($ArmBraking) { $flags += "--arm-braking" }
    if ($CaptureBalance) { $flags += "--capture-balance", "--ankle-balance", "--carrier-com" }
    if ($AnkleBalance) { $flags += "--ankle-balance", "--carrier-com" }
    if ($PickupLaneMm) { $flags += "--pickup-lane-mm", "$PickupLaneMm" }
    if ($BearingStop) { $flags += "--bearing-stop" }
    if ($SeatedLift) { $flags += "--seated-lift" }
    if ($BilateralMiddle) { $flags += "--bilateral-middle" }
    if ($TensionLift) { $flags += "--tension-lift" }
    if ($MiddleClearance) { $flags += "--middle-clearance" }
    if ($SupportContinuity) { $flags += "--support-continuity" }
    if ($OutsideTab) { $flags += "--outside-tab" }
    if ($PivotReceiver) { $flags += "--pivot-receiver" }
    if ($EntryArmIK) { $flags += "--entry-arm-ik" }
    if ($EntrySnapshot) { $flags += "--entry-snapshot", $EntrySnapshot }
    if ($ProtectedEntry) { $flags += "--protected-entry" }
    if ($SweepWrist) { $flags += "--sweep-wrist" }
    if ($GuardPressFinger) { $flags += "--guard-press-finger" }
    if ($CapturePinch) { $flags += "--capture-pinch" }
    if ($PalmStopGapMm) { $flags += "--palm-stop-gap-mm", "$PalmStopGapMm" }
    if ($FeedWrench) { $flags += "--feed-wrench" }
    if ($GripInsertMm) { $flags += "--contour-mm", "$GripInsertMm" }
    if ($TorsionRadiusMm) { $flags += "--torsion-radius-mm", "$TorsionRadiusMm" }
    if ($PatchWrenchScale) { $flags += "--patch-wrench-scale", "$PatchWrenchScale" }
    if ($HalfStep) { $flags += "--half-step" }
    if ($ThumbNotch) { $flags += "--thumb-notch" }
    if ($TrayDepthMm) { $flags += "--tray-depth-mm", "$TrayDepthMm" }
    if ($LiftStance) { $flags += "--lift-stance" }
    if ($UnloadTray) { $flags += "--unload-tray" }
    if ($ContactCarry) { $flags += "--contact-carry" }
    if ($MeteredPickup) { $flags += "--metered-pickup" }
    if ($WebDetent) { $flags += "--web-detent" }
    if ($ClearSnapshot) { $flags += "--clear-snapshot" }
    if ($ShoulderSpace) { $flags += "--shoulder-space" }
    if ($null -ne $EntryOffsetMm) { $flags += "--entry-offset-mm", "$EntryOffsetMm" }
    if ($RearSpanMm) { $flags += "--rear-span-mm", "$RearSpanMm" }
    if ($SettlePinch) { $flags += "--settle-pinch" }
    if ($CenterPinch) { $flags += "--center-pinch" }
    if ($ThinJaw) { $flags += "--thin-jaw" }
    if ($ReseatTail) { $flags += "--reseat-tail" }
    if ($TransportHold) { $flags += "--transport-hold" }
    if ($PredictiveLipGuard) { $flags += "--predictive-lip-guard" }
    if ($LoadPacedPeel) { $flags += "--load-paced-peel" }
    if ($FixedUpstream) { $flags += "--fixed-upstream", "$FixedUpstream" }
    if ($GuideCutbackMm) { $flags += "--guide-cutback-mm", "$GuideCutbackMm" }
    if ($EarlyIndexGuard) { $flags += "--early-index-guard" }
    if ($LandingShelf) { $flags += "--landing-shelf" }
    if ($PeelPickup) { $flags += "--peel-pickup" }
    if ($WaitOutside) { $flags += "--wait-outside" }
    if ($RadialEntryMm) { $flags += "--radial-entry-mm", "$RadialEntryMm" }
    if ($PinchForceN) { $flags += "--pinch-force-n", "$PinchForceN" }
    if ($RolledEdge) { $flags += "--rolled-edge" }
    if ($FollowPickup) { $flags += "--follow-pickup" }
    if ($PatchLift) { $flags += "--patch-lift" }
    if ($TrackTailFrame) { $flags += "--track-tail-frame" }
    if ($GuideRow) { $flags += "--guide-row", "$GuideRow" }
    if ($SlottedTray) { $flags += "--slotted-tray" }
    if ($DrumGuard) { $flags += "--drum-guard" }
    if ($SurfaceLift) { $flags += "--surface-lift" }
    if ($ContactLift) { $flags += "--contact-lift" }
    if ($RetainPreload) { $flags += "--retain-preload" }
    if ($FoldedTab) { $flags += "--folded-tab" }
    if ($IndexEdge) { $flags += "--index-edge", "$IndexEdge" }
    if ($RepairPinch) { $flags += "--straddle-tab", "--repair-pinch" }
    if ($StraddleTab) { $flags += "--straddle-tab" }
    if ($OrientTab) { $flags += "--orient-tab" }
    if ($ParkSpare) { $flags += "--park-spare" }
    if ($PlantCarrier) { $flags += "--balance-feed", "--carrier-stance", "100", "--ankle-damping" }
    if ($EdgeTray) { $flags += "--edge-tray" }
    if ($PhaseBalance) { $flags += "--carrier-com", "--phase-balance" }
    if ($CarrierCom) { $flags += "--carrier-com" }
    if ($SteadyOffer) { $flags += "--steady-offer" }
    if ($PlannedTipServo) { $flags += "--planned-tip-servo" }
    if ($PlannedEntryForce) { $flags += "--planned-entry-force" }
    if ($PlannedEntry) { $flags += "--planned-entry", $PlannedEntry }
    if ($EntryClearance) { $flags += "--entry-clearance" }
    if ($GuideClearance) { $flags += "--guide-clearance", "--pinch-clearance" }
    if ($NarrowGuide) { $flags += "--narrow-guide", "--feed-guide" }
    if ($ParkAtHandle) { $flags += "--park-at-handle" }
    if ($null -ne $PregraspSnapshotS) { $flags += "--pregrasp-snapshot-s", "$PregraspSnapshotS" }
    if ($PinchSnapshot) { $flags += "--pinch-snapshot", $PinchSnapshot }
    if ($CupSupport) { $flags += "--cup-support" }
    if ($SupportCradle) { $flags += "--support-cradle" }
    if ($HangAngle) { $flags += "--hang-angle", "$HangAngle" }
    if ($ContactServo) { $flags += "--contact-servo", "$ContactServo" }
    if ($MarkedPress) { $flags += "--marked-press" }
    if ($FaceTab) { $flags += "--face-tab", "--stage-tab", "--surface-pinch", "--surface-wrist" }
    if ($AssemblyLoad) { $flags += "--assembly-load" }
    if ($BalanceFeed) { $flags += "--balance-feed", "--balance-receiver", "--carrier-stance", "20", "--ankle-damping" }
    if ($AttitudeHold) { $flags += "--attitude-hold" }
    if ($PalmRest) { $flags += "--palm-rest"; if (!$TorsionRadiusMm) { $flags += "--torsion-radius-mm", "2" } }
    if ($Tripod) { $flags += "--tripod" }
    if ($LoadShare) { $flags += "--load-share" }
    if ($RelativeGrasp) { $flags += "--relative-grasp" }
    if ($PickupRest) { $flags += "--pickup-rest" }
    if ($ContactClock) { $flags += "--contact-clock" }
    if ($AuditedRadius) { $flags += "--audit-path", "--orbit-radius", "$AuditedRadius" }
    if ($SeatedSequence) { $flags += "--seated-sequence" }
    if ($SpindleSupport) { $flags += "--support-spindle" }
    if ($Separated) { $flags += "--separation-m", ".06" }
    if ($ContactPath) { $flags += "--contact-path" }
    if ($ParkGapMm) { $flags += "--park-gap-mm", "$ParkGapMm" }
    if ($FingerReflex) { $flags += "--finger-reflex" }
    if ($SnapshotOnly) {
        if (-not $HandoffSnapshot) { throw "SnapshotOnly requires a HandoffSnapshot path" }
        $flags += "--snapshot-only"
    }
    if ($OpenTab) { $flags += "--open-stage", "--stage-tab", "--feed-guide" }
    if ($StrictScreen) { $flags += "--strict-screen" }
    if ($SurfaceLock) { $flags += "--surface-lock" }
    if ($HandoffSnapshot) { $flags += "--handoff-snapshot", $HandoffSnapshot }
    if ($HardwareForce) { $flags += "--hardware-force", "--carrier-wrench" }
    if ($SideEntry) { $flags += "--side-entry" }
    if ($SplitFeed) { $flags += "--split-feed", "--pivot-grasp" }
    if ($PressureFirst) { $flags += "--sync-receiver", "--pad-force-follow", "--anchor-gain", ".5" }
    if ($GuardPinky) { $flags += "--guard-pinky" }
    if ($YieldCarrier -and $NearWound) { $flags += "--compliant-transport" }
    if ($NearWound) {
        $flags += '--near-wound-seed', "$d/precontact_controller_seed.json"
    } else {
        $flags += '--park-carrier-digits', '--compliant-transport'
    }
    $entry = if ($RecordDemo) { "work/bandage_hierarchy/record_bedside_demo.py" } else { "work/bandage_hierarchy/replay_dual_spool_cloth.py" }
    & work/retarget_env/Scripts/python.exe $entry $p @flags
    if ($LASTEXITCODE) { throw "Simulation exited with $LASTEXITCODE" }
} finally {
    Pop-Location
}
