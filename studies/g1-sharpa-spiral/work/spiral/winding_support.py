"""Receiver-side preload and torque-driven fingertip adjustments at 500 Hz."""
import numpy as np

def smooth(x):
    s=max(0.,min(1.,x))
    return s**3*(10.-15.*s+6.*s*s)

class TransferSupport:
    """All shifts and counter-roll arc lengths use millimetres. Force redistribution
    uses newtons. tip_extend, middle_extend and thumb_turn are in degrees.
    Times use seconds from winding onset except ease_place and ease_finish
    (Gaussian widths in ms). approach_load, carry_squeeze and tail_brake are
    relative changes in force. follow_mp, follow_back, middle_follow and
    ring_clear are in degrees. moment_first and moment_next scale pad offsets
    in mm, not externally applied torques.
    catch_in and donor_axis translate just the left index along the spool
    axis (mm). roll_on and roll_off act along the pad normal (mm). The
    post-grip MCP adjustments, free_spread and third_flex are in degrees.
    late_share and share_first affect normal loads in N. first_track and
    follow_rim are right index axial corrections in mm. catch_lead is a
    left index normal offset in mm. quiet_ms is a Gaussian width in ms.
    spare_first, spare_free and spare_last are CMC offsets in degrees.
    seed_mm sets the unloaded right index preposition in mm. phase_seed
    advances the recovery ramp in seconds. raise_clear, last_clear and
    hold_clear are additional left CMC offsets in degrees. start_ms,
    bridge_ms and late_ms are Gaussian widths on reference angles only.
    Optional trial controls: brace_n is a relative squeeze, brace_t offsets
    the two tips tangentially, brace_shift and brace_tip move the middle
    pad and thumb axially, and brace_return offsets the index (all mm).
    share_late redistributes normal load in N.
    thumb_slow changes the fourth approach in mm with a slow_ms return
    centred at slow_time. thumb_brake and mid_brake give the incoming pads
    clearance in mm. thumb_exit is a normal offset in mm for the departing
    right thumb. palm_room and carry_room are local CMC offsets in degrees.
    release_room and finish_room are left CMC offsets in degrees at
    roll set-down and final release. index_cushion is a fourth-transfer
    left index pad normal offset in millimetres.
    tail_ring and tail_pinky are right MCP flexion increments in degrees
    during approach to the cut web. tail_pip and tail_dip straighten the
    distal ring links in degrees to maintain clearance from the thumb.
    tail_delay and tail_ease shift and lengthen the little finger opening
    ramp in seconds.
    cut_draw and cut_hold are left-hand travel in mm along the departing
    web during blade closure and before engagement. Neither changes the
    applied forces or cut condition. cut_tilt is in degrees, about the
    axis perpendicular to both the reel axis and the outgoing web.
    cut_finish reserves part of the draw, in mm, for the end of closure.
    edge_follow compensates for a short insertion of the cloth in the
    blades. edge_tilt is an optional left reel tilt in degrees, blended
    in only when the measured offset also calls for right-hand travel.
    carry_lift, hold_room and rest_room add left CMC abduction in degrees
    during lift, after the last catch and during hand withdrawal.
    opposed_travel scales thumb standoff (mm/mm) when the approaching
    index is farther from the reel than expected at the last exchange.
    close_gain increases outward index travel for a shorter measured
    lead-in. close_limit bounds that extra target in mm.
    close_middle shares a fraction of this standoff with the next
    receiving pad while the index settles on the reel. middle_lag_ms
    shortens the ramp to focus that correction near contact.
    seat_follow feeds the measured pad standoff into an axial motion
    after the receiver has landed. seat_rise_ms sets time to full travel.
    seat_recovery_ms shortens the return ramp so the opposed pads can
    share the load from a neutral pose.
    seat_opposition offsets the incoming thumb along its pad normal
    as a fraction of the measured index standoff.
    pad_ease is the fraction of measured standoff to add during
    early loading. The total extra stroke is bounded at 40 micrometres.
    donor_follow is the right-pad axial stroke in mm after takeover.
    web_lead requests a small travel in mm along the payout tangent,
    starting at web_onset seconds relative to the start of wrapping.
    late_return_ms advances the end of the receiver reach ramp and
    late_middle shares the measured gap with the receiving middle pad.
    body_bridge shifts weight during the transition to the shears.
    body_reach and body_sway set the press and set-down amplitudes.
    body_wrap covers all transfers. body_finish follows only the last arc.
    seat_lead sets the share of travel prepared on the unloaded side.
    seam_pitch (degrees) tilts the left tripod for a shallow seam.
    shear_seat advances the scissors along their closing axis in mm.
    shear_lag briefly holds the moving handle back in mm before closing.
    thumb_space is an extra CMC abduction offset in degrees. touch_ms is
    the time constant (ms) of the receiver torque compensation. offload_mm
    eases the departing index axially. middle_yield is a radial offset
    (mm) of the receiving middle finger during right-hand release.
    share_extend lengthens the receiving index support in seconds.
    middle_arc and index_arc soften first contact at the last pickup
    using paired inward/outward normal reference ramps, in mm.
    rate_damping adds a fraction of nominal velocity damping on the
    fast component of left finger tracking error during handover.
    first_travel and third_travel are axial right index excursions in mm.
    release_follow is the axial retreat (mm) during the second transfer.
    takeup_arc is the right tripod's tangential correction in mm on
    approach to the fourth transfer, gated by the sensed web tension.
    middle_travel is the fourth receiver middle pad's axial excursion (mm).
    A positive middle_lead_ms starts the excursion earlier. lift_room and
    cradle_room apply local CMC abduction offsets in degrees.
    Other blend durations use seconds.
    The legacy control path has exactly zero increments when these options are omitted.
    """
    original=('anticipate','preload','counter','recover','donor','shift_mm',
           'redistribute','extend_trim','regrip','second')
    names=original+('index_share','align_mm','spread_ratio','tail_share','first_scale','second_only','pad_boost','align_time','thumb_lift_mm','settle_gain',
           'lift_left','float_near','float_far','arc_right','arc_middle','lead_left','start_lift','last_pull',
           'thumb_float','return_lift','first_tail','second_align','flare_left','tip_extend','tip_lag','thumb_turn','middle_extend','tip_rise','tip_fall','set_down','set_clear','level_deg',
           'take_lead','trim_return','ease_place','pad_return',
           'follow_mp','follow_back','moment_first','moment_next','moment_lag','tail_brake',
           'tilt_share','fade_start','fade_span','return_tilt','return_lag','return_fade','return_span','return_ratio',
           'carry_squeeze','ring_clear','middle_follow','carry_bias','index_relief','approach_load','approach_brake',
           'ease_finish','ease_donor','ease_receiver','ease_first','ease_tool',
           'catch_axis','pivot_curve','spread_wrist',
           'thumb_margin','arm_weight','end_pin','pivot_rise','middle_retreat',
           'pregrasp_ms','palm_bias','first_open','third_open','bias_weight','first_axis',
           'release_shear','soft_arrival','local_thumb','lift_bias','last_bias','release_arc',
           'release_index','first_end','middle_clearance','thumb_dip','touch_right',
           'wrap_hold','wrap_arc','wrap_shift','pull_mm','extra_pinch','reach_ms',
           'place_rise','place_trim','free_spread','third_lag','third_span','roll_off',
           'roll_on','advance_pip','third_flex','third_fade','third_start',
           'catch_in','donor_axis','land_span','land_end','clear_mp','late_share',
           'thumb_return','post_reach','spare_first','spare_last','spare_free',
           'catch_lead','catch_time','catch_fade','first_track','quiet_ms','share_first',
           'follow_rim','brace_n','brace_t','brace_shift','brace_tip','seed_mm','brace_return','last_clear','start_ms','bridge_ms','late_ms','raise_clear','hold_clear','phase_seed','share_late','thumb_slow','slow_time','slow_ms','palm_room',
           'thumb_brake','mid_brake','thumb_exit','carry_room','release_room','finish_room','index_cushion','tail_ring','tail_pinky','tail_pip','tail_dip','cut_draw','cut_hold','cut_tilt','shear_seat','tail_delay','tail_ease','thumb_space','touch_ms','offload_mm','middle_yield','share_extend','middle_arc','index_arc','rate_damping')

    names+=('first_travel','third_travel','takeup_arc','release_follow','cut_finish','shear_lag')
    # Normal approach shaping in mm. The clock starts at winding onset.
    names+=('index_standoff','index_seat','middle_float','palm_sweep')
    names+=('middle_travel','middle_lead_ms','lift_room','cradle_room')
    # These gains act on the motor requests, never the physical contact loads.
    servo_options=('release_damping','release_blend','parking_damping','cut_damping','withdraw_damping',
                   'first_soft','third_soft','index_soft','unload_feed','unload_blend')
    names+=servo_options
    names+=('open_lag_ms','arrival_trim','arrival_gate','return_room','late_arrival','late_thumb')
    names+=('seat_cushion','free_ms','pass_room','finish_draw','late_onset','wrist_space','edge_follow','edge_tilt')
    names+=('hold_room','rest_room','carry_lift','opposed_travel')
    names+=('close_gain','close_limit','return_ms','rise_lag_ms','close_middle','middle_lag_ms')
    names+=('seat_follow','seat_recovery_ms','seat_rise_ms','seat_opposition','seam_pitch','seat_lead')
    names+=('pad_ease','donor_follow','body_reach','body_sway','body_wrap','body_finish','web_lead','web_onset','body_flow','body_smooth','body_map','body_balance','late_return_ms','late_middle','body_bridge','body_dip','hold_filter_ms')


    names+=('body_follow','seat_tau_ms','carry_blend','seat_blend','pad_lag_ms','pad_start','body_pickup','seat_fade')

    def __init__(self,params):
        self.opts={k:float(params.pop(k,0.)) for k in self.names}
        if not np.isfinite(list(self.opts.values())).all() or self.opts['extend_trim']<0.:
            raise ValueError('Invalid transfer support parameters')
        self.__dict__.update(self.opts)
        if not (0. <= self.open_lag_ms <= 12. and 0. <= self.release_blend <= 1. and 0. <= self.unload_blend <= 1.
                and self.release_blend*self.unload_blend==0. and self.unload_feed <= 1.
                and all(0. <= self.opts[g] <= 1.30 for g in self.servo_options)):
            raise ValueError('invalid unload feedback settings')
        if (abs(self.middle_travel)>.50 or abs(self.middle_lead_ms)>40.
                or not 0.<=self.lift_room<=.08 or not 0.<=self.cradle_room<=.08):
            raise ValueError('invalid middle travel or thumb lift clearance')
        if (max(abs(self.index_standoff),abs(self.index_seat),abs(self.middle_float))>.55
                or not 0.<=self.palm_sweep<=.08):
            raise ValueError('invalid receiving hand clearance')
        if not 0. <= self.release_follow <= .40:
            raise ValueError('invalid second transfer retreat')
        if max(abs(self.first_travel),abs(self.third_travel))>.55 or abs(self.takeup_arc)>.45:
            raise ValueError('invalid transfer travel')
        if not 0.<=self.arrival_trim<=4.:
            raise ValueError('invalid approach gain')
        if not (0. <= self.close_gain <= 24. and 0. <= self.close_limit <= .040 and
                0. <= self.return_ms <= 12. and 0. <= self.rise_lag_ms <= 5. and
                abs(self.close_middle)<=2. and (not self.close_middle or self.close_gain) and
                0.<=self.middle_lag_ms<=14. and (not self.middle_lag_ms or self.close_middle) and
                0.<=self.seat_follow<=8. and (not self.seat_follow or self.close_gain) and
                0.<=self.seat_recovery_ms<=58. and (not self.seat_recovery_ms or self.seat_follow) and
                (not self.seat_rise_ms or self.seat_follow and 20.<=self.seat_rise_ms<=44.) and
                abs(self.seat_opposition)<=.30 and (not self.seat_opposition or self.seat_follow) and
                0.<=self.seat_lead<=1. and (not self.seat_lead or self.seat_follow) and
                (not self.close_gain or self.arrival_trim and self.close_limit)):
            raise ValueError('invalid index standoff')
        if not (-3. <= self.late_return_ms <= 5. and abs(self.late_middle) <= 2.
                and (self.late_arrival or not (self.late_return_ms or self.late_middle))):
            raise ValueError('invalid late arrival damping')
        self.held_error = None
        if not 0. <= self.body_pickup <= 1.3 or (self.body_pickup and not self.body_follow):
            raise ValueError('invalid pickup posture')
        if not (0. <= self.body_follow <= 1.3 and (not self.body_follow or self.body_bridge and self.body_dip)):
            raise ValueError('invalid follow-through posture')
        if not (0. <= self.pad_lag_ms <= 4. and (not self.pad_start or
                self.pad_lag_ms and 6.324 <= self.pad_start <= 6.68)):
            raise ValueError('invalid pad command easing')
        if self.seat_fade and not (self.seat_tau_ms and 12.09 <= self.seat_fade <= 13.15):
            raise ValueError('invalid seat fade')
        if not (0. <= self.seat_tau_ms <= 6. and 0. <= self.carry_blend <= 1.
                and 0. <= self.seat_blend <= 1.
                and (not (self.seat_tau_ms or self.carry_blend or self.seat_blend) or self.touch_ms)):
            raise ValueError('invalid tactile torque smoothing')
        if not 0. <= self.hold_filter_ms <= 24.:
            raise ValueError('invalid hold feedback filter')
        if not 0. <= self.body_dip <= 1.3 or (self.body_dip and not self.body_bridge):
            raise ValueError('invalid tool lean')
        if not 0. <= self.body_bridge <= 1.3 or (self.body_bridge and not self.body_flow):
            raise ValueError('invalid tool reach posture')
        if not 0. <= self.body_balance <= 1. or (self.body_balance and not self.body_flow):
            raise ValueError('invalid pelvis balance')
        if not 0. <= self.body_map <= 1. or (self.body_map and not self.body_flow):
            raise ValueError('invalid wrist feedback transfer')
        if self.body_smooth and (not self.body_flow or not 10.<=self.body_smooth<=150.):
            raise ValueError('invalid coordination filter')
        if not 0.<=self.body_flow<=1.3 or (self.body_flow and (self.body_finish or self.body_wrap)):
            raise ValueError('invalid winding posture')
        self.close_mm=0.
        self.lead_fraction=0.
        if not (abs(self.web_lead)<=.060 and (not self.web_onset or 6.096<=self.web_onset<=6.17)):
            raise ValueError('invalid web lead')
        if (not 0.<=self.pad_ease<=1. or not -.4<=self.donor_follow<=.4
                or not all(0.<=w<=1.3 for w in (self.body_reach,self.body_sway,self.body_wrap,self.body_finish)) or (self.body_wrap and self.body_finish)):
            raise ValueError('invalid pad or body travel')
        if not (0.<=self.return_room<=.08 and (self.arrival_gate==0. or .64<=self.arrival_gate<=.85)):
            raise ValueError('invalid fourth approach or thumb offset')
        if not (0.<=self.late_arrival<=4. and abs(self.late_thumb)<=1.):
            raise ValueError('invalid late grasp adjustment')
        if not 0. <= self.seat_cushion <= .15:
            raise ValueError('invalid receiving thumb cushion')
        if not all(0. <= x <= .045 for x in (self.hold_room,self.rest_room,self.carry_lift)):
            raise ValueError('invalid CMC clearance adjustment')
        if (not 0. <= self.opposed_travel <= 1. or
                (self.opposed_travel and not self.late_arrival)):
            raise ValueError('opposing thumb correction needs an active index approach')
        if not (0. <= self.free_ms <= 45. and 0. <= self.pass_room <= .05 and
                0. <= self.finish_draw <= .25 and self.cut_draw+self.cut_hold+self.finish_draw <= 2.5):
            raise ValueError('invalid final clearance, finger blend or cutting take-up')
        if self.late_onset and not max(.70,self.arrival_gate or .730) <= self.late_onset <= .82:
            raise ValueError('overlapping approach thresholds')
        if not 0. <= self.wrist_space <= .65:
            raise ValueError('invalid wrist clearance')
        if not 0. <= self.edge_follow <= 1.5:
            raise ValueError('invalid edge alignment gain')
        if self.seam_pitch and (not self.edge_follow or self.edge_tilt or abs(self.seam_pitch)>.18
                                or not 0. <= self.cut_tilt+self.seam_pitch <= .65):
            raise ValueError('invalid seam pitch correction')
        self.seam_weight=0.
        if self.edge_tilt and (not self.edge_follow or abs(self.edge_tilt)>.18
                               or not 0. <= self.cut_tilt+self.edge_tilt <= .65):
            raise ValueError('invalid conditional edge tilt')
        self.edge_shift_mm=0.
        self.late_error=0.
        self.arrival_error=0.
        self.roll_adjust=0.
        if not (0.<=self.thumb_space<=.12 and 0.<=self.touch_ms<=2.5 and
                -.65<=self.offload_mm<=.65 and -.45<=self.middle_yield<=.45 and
                0.<=self.share_extend<=.25):
            raise ValueError('invalid receiver settings')
        if not 0.<=self.rate_damping<=1.3:
            raise ValueError('invalid receiver damping')
        if abs(self.middle_arc)>.35 or abs(self.index_arc)>.35:
            raise ValueError('invalid pad approach')
        if min(self.cut_draw,self.cut_hold)<0. or self.cut_draw+self.cut_hold>2.5:
            raise ValueError('invalid cut draw distance')
        if not 0. <= self.cut_finish <= min(self.cut_draw,.45):
            raise ValueError('invalid final draw')
        if not 0.<=self.cut_tilt<=.65:
            raise ValueError('invalid cut tilt')
        if not -.8<=self.shear_seat<=1.:
            raise ValueError('invalid scissors alignment')
        if not 0. <= self.shear_lag <= .90:
            raise ValueError('invalid closing lead-in')
        self.draw_m=self.cut_angle=self.seat_m=self.handle_m=0.
        if (not 0. <= self.thumb_return <= .45 or self.third_span <= -.086
            or self.advance_pip < 0. or self.land_span < 0. or self.catch_fade < 0.
            or not 0.<=self.slow_ms<=180. or not 0.<=self.slow_time<=8.
            or (self.tip_rise or .113)+self.third_fade<=0.):
            raise ValueError('invalid left finger blend timing')
        if (not -.1<=self.phase_seed<=.2 or self.brace_n<=-1. or
                not 0.<=self.start_ms<=32 or not 0.<=self.bridge_ms<=45 or
                not 0.<=self.late_ms<=45):
            raise ValueError('invalid first exchange or reference blend')
        self.arc=self.arc_m=0.
        self.thumb_open=self.index_open=self.right_arc=self.last_arc=0.
        self.effort=0.
        self.shift=self.reserve=self.align=self.opening=0.
        self.log=[]
        self.extension=self.middle=self.set_open=self.level=0.
        self.seat=0.
        self.pivot=self.ring=0.
        self.brace_arc=self.brace_shift_now=self.brace_tip_now=0.
        self.index_axis=0.
        self.left_axis=0.
        self.shear_relief=self.mid_touch=self.soft_touch=self.exit_arc=self.exit_index=self.open_pip=self.cushion=self.stretch_guide=0.

    def clear_tail(self,nom,t):
        """Curl the two unloaded digits while moving the right thumb up to the tail."""
        if not (0.<=self.tail_ring<=12. and 0.<=self.tail_pinky<=17.
                and 0.<=self.tail_pip<=12. and 0.<=self.tail_dip<=12.):
            raise ValueError('finger curl must leave room below the joint stops')
        if not (self.tail_ring or self.tail_pinky or self.tail_pip or self.tail_dip):
            return
        if not (0.<=self.tail_delay<=.24 and 0.<=self.tail_ease<=.4):
            raise ValueError('invalid little finger reopening window')
        from settle_plan import quintic
        pulse=quintic((t-25.29)/.435)*quintic((26.96-t)/.46)
        nom[:,20]+=np.deg2rad(self.tail_ring)*pulse
        nom[:,22]-=np.deg2rad(self.tail_pip)*pulse
        nom[:,23]-=np.deg2rad(self.tail_dip)*pulse
        # The nominal little finger already opens quickly after tail contact.
        # Stagger its added flexion release so the two motions do not peak together.
        extra=self.tail_delay+self.tail_ease
        if extra:
            pulse=quintic((t-25.29)/.435)*quintic((26.96+extra-t)/(.46+self.tail_ease))
        nom[:,25]+=np.deg2rad(self.tail_pinky)*pulse

    def ramp(self,t):
        if not self.anticipate:return np.clip((t-6.79)/.20,0.,1.)
        return smooth((t-6.79+self.anticipate)/.24)

    def load(self,t,tension,goal,stable):
        # Winding phase clock starts at 5.60 s. All inputs precede the current step.
        # Allow the index to clear the roll before the donor's axial retreat.
        # Before receiving, delay lone fingertip drag until the tripod arrives.
        u=t-4. if t>4. else t
        # Reduce stored tangential strain before the reel starts to unwind.
        # This redistributes pad motion only. Friction and stiffness are fixed.
        self.shear_relief=self.release_shear*smooth((t+1.92)/.106)*smooth((-1.64-t)/.131)
        self.exit_arc=.001*self.release_arc*smooth((t-4.883)/.101)*smooth((5.092-t)/.083)*smooth(stable[0]/.08)
        self.open_pip=self.middle_clearance*smooth((t-4.901+self.advance_pip)/(.088+self.advance_pip))*smooth((5.105+self.advance_pip-t)/(.090+self.advance_pip))*smooth(stable[0]/.08)
        self.exit_index=self.release_index*smooth((t-4.752)/.115)*smooth((5.24-t)/.11)*smooth(stable[0]/.08)
        self.exit_index+=self.clear_mp*smooth((t-4.826)/.070)*smooth((5.119-t)/.17)*smooth(stable[0]/.08)
        self.exit_index+=self.post_reach*smooth((t-4.962)/.105)*smooth((5.272-t)/.122)*smooth(stable[0]/.08)
        self.cushion=self.touch_right*.001*smooth((t-4.341)/.054)*smooth((4.486-t)/.068)
        self.soft_touch=self.soft_arrival*.001*smooth((t-6.305)/.035)*smooth((6.402-t)/.044)
        # Approach the roll slightly earlier, smoothly easing outward
        # before first thumb load. Positive offsets are outward (mm).
        if self.thumb_slow:
            width=.001*(self.slow_ms or 54.)
            self.soft_touch-=.001*self.thumb_slow*smooth((t-6.20)/.080)*smooth(((self.slow_time or 6.345)+.5*width-t)/width)
        # Alternatively start the outward ramp only near touchdown, and
        # ease the middle finger before closure to redistribute the impulse.
        # A reel closer to the thumb leaves the opposite index farther away.
        # Open the thumb in proportion to that measured reach shortfall, not
        # to simulation time step or to a force not yet observed. Limit the
        # extra travel to the index deadband's 25 micrometre saturation.
        opposing=self.thumb_brake+self.opposed_travel*self.late_error
        self.soft_touch+=.001*opposing*smooth((t-6.314)/.066)*smooth((6.516-t)/.121)
        # The thumb's first contact also excites the two already seated pads.
        # Ease the last part of the approach while the donor still has a
        # measured grip. Return to normal before the donor releases.
        if self.seat_cushion and 6.348<t<6.472:
            envelope=smooth((t-6.348)/.032)*smooth((6.472-t)/.082)
            self.soft_touch+=.001*self.seat_cushion*envelope*smooth(stable[0]/.08)
        self.mid_touch=.001*self.mid_brake*smooth((t-6.245)/.078)*smooth((6.414-t)/.074)
        # Reverse the reference slope before expected contact, easing the
        # normal closing speed without moving the CMC or the reel directly.
        if self.middle_arc:
            self.mid_touch+=.001*self.middle_arc*(2*smooth((t-6.285)/.054)-1)*smooth((t-6.20)/.070)*smooth((6.492-t)/.123)
        if self.middle_yield:
            self.mid_touch+=.001*self.middle_yield*smooth((t-6.56)/.090)*smooth((6.89-t)/.186)
        leave=smooth((u-.755-self.start_lift)/.086)*smooth((1.06-u)/.115)
        approach=smooth((u-2.05)/.125)*smooth((2.37+self.lead_left-u)/.105)
        self.thumb_open=.001*self.thumb_float*smooth((t-3.78)/.24)*smooth((4.34-t)/.19)
        # Preserve the donor contact interlock during the last withdrawal.
        if self.thumb_exit:
            self.thumb_open+=.001*self.thumb_exit*smooth((t-6.674)/.080)*smooth((6.918-t)/.12)*smooth(stable[1]/.08)
        flare=self.flare_left*smooth((u-.819)/.069)*smooth((1.105-u)/.167)
        extra=self.return_lift if t>4. else 0.
        if t>4.:
            leave=smooth((u-.755-self.start_lift+self.third_lag)/(.086+self.third_span))*smooth((1.06-u)/.115)
        self.middle=self.middle_extend*smooth((t-.894)/.094)*smooth((1.168-t)/.135)*smooth(stable[0]/.08)
        # The free end of the reel follows the retreating index if the receiving
        # tripod cannot oppose its tilt. Offset right pad targets along the axis
        # in proportion to their alignment with the departing pad normal.
        ready=smooth(stable[0]/.08)
        # Reallocate normal load only while the first receiver is carrying
        # the roll. Keep the sum of the two opposing fingertip goals fixed.
        if self.share_first and .806<t<1.09:
            move=self.share_first*smooth((t-.806)/.080)*smooth((1.09-t)/.132)*ready
            move=max(-max(0.,goal[1]),min(move,max(0.,goal[2])))
            goal[1]+=move
            goal[2]-=move
        # Temporarily carry the roll with a balanced tripod squeeze.
        # Build before the pressure trough, then return gradually.
        self.brace_arc=self.brace_shift_now=self.brace_tip_now=0.
        if .80<t<1.54:
            share=smooth((t-.82)/.093)*smooth((1.155-t)/.155)*ready
            goal[:3]*=1.+self.brace_n*share
            self.brace_arc=.001*self.brace_t*share
            self.brace_shift_now=.001*self.brace_shift*share
            self.brace_tip_now=.001*self.brace_tip*share
        if self.share_late and .965<t<1.44:
            extra=self.share_late*smooth((t-.965)/.096)*smooth((1.44-t)/.25)*ready
            extra=max(-max(0.,goal[1]),min(extra,max(0.,goal[2])))
            goal[1]+=extra
            goal[2]-=extra
        peel=smooth((u-.811)/.079)*smooth((1.203-u)/.243)*ready
        if t<4:
            mm,lag,fade,span=self.moment_first,self.moment_lag,self.fade_start,self.fade_span
            self.tilt,self.ratio=self.tilt_share,0.
        else:
            mm,lag,fade,span=self.moment_next,self.return_lag,self.return_fade,self.return_span
            self.tilt,self.ratio=self.return_tilt,self.return_ratio
        span=span or .195
        remain=((fade or 1.025)+span-u)/span
        taper=smooth(remain)
        if t>=4. and self.pivot_curve and 0.<remain<1.:
            # Redistribute a small part of the deceleration over the shoulders
            # while preserving endpoint velocity and acceleration.
            taper+=self.pivot_curve*(remain*(1.-remain))**3*(.5-remain)
        rise=(self.pivot_rise if t>=4. else 0.) or .102
        self.pivot=.001*mm*smooth((u-.78-lag+.5*(rise-.102))/rise)*taper*ready
        self.index_axis=.001*self.catch_axis*smooth((t-4.85)/.145)*smooth((5.38-t)/.28)*ready
        if self.donor_follow and self.close_mm and 6.62<t<6.82:
            # Match the donor's axial motion to the rim as load falls.
            self.index_axis-=.001*self.donor_follow*smooth((t-6.62)/.063)*smooth((6.82-t)/.120)*smooth(stable[1]/.08)
        # Take up axial travel during the third handover. Use a wider ramp
        # than the existing edge correction to limit wrist acceleration.
        if self.follow_rim:
            self.index_axis+=.001*self.follow_rim*smooth((t-4.67)/.326)*smooth((5.45-t)/.34)*ready
        self.index_axis+=.001*self.first_axis*smooth((t-.81)/.145)*smooth(((self.first_end or 1.68)-t)/(.24 if self.first_end else .45))*ready
        # Follow the moving rim only during load exchange, before the carry.
        if self.first_track:
            self.index_axis+=.001*self.first_track*smooth((t-.835)/.106)*smooth((1.116-t)/.154)*ready
        # Preposition while unloaded. Roll the finger toward nominal while
        # carrying, so the carry does not need an abrupt reverse correction.
        if self.seed_mm:
            self.index_axis-=.001*self.seed_mm*smooth((t-.20)/.20)*smooth((.982-self.phase_seed-t)/.152)
        if self.offload_mm:
            # Withdraw along the spool axis only once the opposite tripod has loaded.
            self.index_axis-=.001*self.offload_mm*smooth((t-6.55)/.132)*smooth((6.985-t)/.162)*smooth(stable[1]/.080)
        if self.release_follow and 2.498 < t < 2.917:
            # Ease the positive axial recoil of the donor pad as it unloads.
            # Wait for the opposite tripod and return only after opening.
            phase=smooth((t-2.498)/.127)*smooth((2.917-t)/.178)
            self.index_axis-=.001*self.release_follow*phase*smooth(stable[1]/.080)
        # The receiver tends to lag the advancing rim as the donor lets go.
        # Lead during its loaded part, then unwind over the longer carry.
        travel=self.first_travel if t<4. else self.third_travel
        if travel:
            onset=.857 if t<4. else .901
            self.index_axis+=.001*travel*smooth((u-onset)/.122)*smooth((1.692-u)/.53)*ready
        if self.brace_return:
            self.index_axis+=.001*self.brace_return*smooth((t-.995)/.145)*smooth((1.63-t)/.415)*ready
        self.left_axis=.001*(-self.catch_in*smooth((t-2.04)/.13)*smooth(((self.land_end or 2.335)-t)/(self.land_span or .125))
                    + self.donor_axis*smooth((t-4.748)/.092)*smooth((4.996-t)/.130)*ready)
        # Neighbouring fingers clear the shifted rim with small MCP rotations.
        self.middle+=(self.follow_mp if t<4 else self.follow_back)*peel
        self.ring=self.ring_clear*smooth((t-4.77)/.08)*smooth((5.04-t)/.13)
        self.middle+=self.middle_follow*smooth((t-4.905)/.096)*smooth((5.25-t)/.164)
        # The donor middle finger passes the reel edge, then clears the arm.
        self.middle-=self.middle_retreat*smooth((t-4.994)/.104)*smooth((5.31-t)/.145)*ready
        if 4.8<t<6.2:
            goal[1]+=self.index_relief*smooth((t-4.825)/.112)*smooth((5.37-t)/.21)
        # Move the distal joint earlier to round off the reversal in flexion.
        rise=self.tip_rise or .113
        fall=self.tip_fall or .197
        begin=.783+self.tip_lag
        if t>4.:
            rise+=self.third_fade
            begin+=self.third_start
        end=begin+rise+.063+fall
        self.extension=(self.tip_extend+(self.third_flex if t>4. else 0.))*smooth((u-begin)/rise)*smooth((end-u)/fall)*smooth(stable[0]/.08)
        self.index_open=.001*(((self.lift_left+extra)*leave+flare)*smooth(stable[0]/.08)+
                                (self.float_near if t<4. else self.float_far)*approach)
        # Ease into the second catch and unload after the right grip is established.
        self.index_open+=.001*(self.roll_on*smooth((t-2.13)/.115)*smooth((2.36-t)/.075)
                               +self.roll_off*smooth((t-4.65)/.113)*smooth((4.99-t)/.13)*ready)
        # Delay the last approach until the index and adjacent pads can share load.
        if self.catch_lead:
            self.index_open+=.001*self.catch_lead*smooth((t-6.11)/.14)*smooth(((self.catch_time or 6.41)-t)/(self.catch_fade or .12))
        # Brake normal approach before tip contact, then unwind the
        # correction while the thumb and middle finger take their loads.
        if self.index_cushion:
            self.index_open+=.001*self.index_cushion*smooth((t-6.235)/.088)*smooth((6.404-t)/.073)
        if self.index_arc:
            self.index_open+=.001*self.index_arc*(2*smooth((t-6.262)/.056)-1)*smooth((t-6.17)/.080)*smooth((6.427-t)/.102)
        # Prevent the index from grazing twice ahead of the tripod. Let it
        # take load as the middle pad seats. Keep the normal targets smooth
        # as the regular tactile force controller takes over.
        if 6.15<t<6.49 and (self.index_standoff or self.index_seat or self.middle_float):
            flank=smooth((t-6.171)/.092)*smooth((6.327-t)/.048)
            seat=smooth((t-6.289)/.058)*smooth((6.475-t)/.115)
            self.index_open+=.001*(self.index_standoff*flank-self.index_seat*seat)
            self.mid_touch+=.001*self.middle_float*(2*smooth((t-6.278)/.046)-1)*smooth((t-6.18)/.08)*smooth((6.46-t)/.115)
        # The receiving middle pad tends to drift toward the roll centre
        # before normal force builds. Travel with the surface, then ease
        # back under load. Units are mm and ms relative to winding onset.
        self.middle_axial=0.
        if self.middle_travel and 6.23<t<6.69:
            v=t+.001*self.middle_lead_ms
            self.middle_axial=.001*self.middle_travel*smooth((v-6.295)/.105)*smooth((6.64-v)/.210)
        self.right_arc=.001*(self.arc_right*smooth((t-.83)/.20)*smooth((1.62-t)/.5)
                             +self.arc_middle*smooth((t-1.97)/.40)*smooth((2.73-t)/.34))
        self.last_arc=.001*self.last_pull*smooth((t-6.51)/.30)*smooth((7.4-t)/.47)
        # Right tripod takes over twice. Redistribute normal loads as the
        # left fingers unload and pre-empt the short axial traction transient.
        if .51<t<6.74:
            u=t-4. if t>=4.5 else t
            # A negative lead delays the second right-hand alignment in seconds.
            # The first transfer and sensed release interlock stay unchanged.
            onset=smooth((u-.68-self.align_time+(self.take_lead if t>=4.5 else 0.))/.17)
            if t<4.5:onset*=0. if self.second_only else 1.+self.first_scale
            support=onset*smooth((1.35-u)/.28)
            # Allow a small additional common pinch only when web load drops.
            if self.settle_gain and t<1.4:
                weight=smooth((u-.82)/.085)*smooth((1.17-u)/.14)
                goal[:3]*=1.+weight*self.settle_gain*smooth((.32-tension)/.21)
            exit_load=smooth((u-1.91)/.24)*smooth((2.65-u)/.18)
            share=self.index_share*support-(self.tail_share+(self.first_tail if t<4.5 else 0.))*exit_load
            if t>=4.5:share+=support*self.trim_return
            goal[1]+=share+self.pad_boost*support
            if t>=4.5:
                goal[1]+=self.pad_return*smooth((u-.785)/.17)*smooth((1.35-u)/.28)
            goal[2]-=share
            self.align=.001*(self.align_mm+(self.second_align if t>=4.5 else 0.))*onset*smooth((2.41-u)/.61)
            self.align+=.001*self.carry_bias*smooth((t-4.85)/.145)*smooth((6.41-t)/.61)
        else:self.align=0.
        # Once the table supports the reel, unload the tripod together.
        # Keep the middle pad from peeling off first. Clear the thumb on retreat.
        self.level=np.deg2rad(self.level_deg)*smooth((t-17.55)/.74)*smooth((18.96-t)/.28)
        # Remove excess table preload before the fingers start to open.
        # Translate the reference for all three pads as one, in metres.
        self.seat=.001*smooth((t-17.55)/.74)*smooth((18.95-t)/.27)
        self.set_open=.001*self.set_clear*smooth((t-18.555)/.085)*smooth((18.89-t)/.15)
        if self.set_down and 18.38<t<18.64:
            balance=self.set_down*smooth((t-18.38)/.12)*smooth((18.64-t)/.08)
            share=min(max(0.,goal[4])*.5,balance)
            goal[4]-=share
            goal[5]+=share
        # Add a shared motion along the deployed band. The pose correction
        # follows the last measured tangent; it never sets the spool pose.
        coupled=smooth((t-6.365)/.110)*smooth((6.705-t)/.170)
        self.stretch_guide=.001*self.pull_mm*coupled
        # Maintain a small positive feed while the last columns detach.
        self.draw_m=.001*((self.cut_draw-self.cut_finish)*smooth((t-14.900)/.125)+
                          self.cut_finish*smooth((t-14.955)/.070)+
                          self.cut_hold*smooth((t-14.515)/.315))*smooth((15.38-t)/.254)
        # Ramp the common left pad targets along the measured tangent during
        # the closing stroke, without applying a direct force to the cloth.
        if self.finish_draw and 14.96<t<15.19:
            self.draw_m+=.001*self.finish_draw*smooth((t-14.96)/.060)*smooth((15.19-t)/.14)
        self.cut_angle=np.deg2rad(self.cut_tilt)*smooth((t-14.69)/.18)*smooth((15.38-t)/.254)
        if self.seam_weight and t>14.710:
            # Correct reel pitch with the left pad tripod. Take up a
            # shallowly inserted edge even inside the shear's dead band.
            aim=smooth((t-14.710)/.155)*smooth((15.38-t)/.254)
            self.cut_angle+=np.deg2rad(self.seam_pitch)*self.seam_weight*aim
        self.seat_m=.001*self.shear_seat*smooth((t-14.50)/.32)*smooth((15.50-t)/.32)
        # Retain a little more travel for the index and middle fingers
        # near closure. The thumb still follows the fixed handle.
        if self.edge_shift_mm and 14.710<t<15.42:
            # Smoothly shift all three right fingertip goals, keeping the
            # relative handle closure commanded below unchanged.
            aim=smooth((t-14.710)/.155)
            self.seat_m-=.001*self.edge_shift_mm*aim*smooth((15.42-t)/.25)
            if self.edge_tilt:
                # Keep more of the remaining extension at the last intact
                # edge. Blend out with the original draw during withdrawal.
                self.cut_angle+=np.deg2rad(self.edge_tilt)*smooth(self.edge_shift_mm/.20)*aim*smooth((15.38-t)/.254)
        self.handle_m=.001*self.shear_lag*smooth((t-14.82)/.120)*smooth((15.013-t)/.056)
        goal[2]+=self.extra_pinch*coupled
        goal[4]+=self.late_share*smooth((t-6.34)/.075)*smooth((6.62+self.share_extend-t)/.115)*smooth(stable[0]/.08)
        if not 1.55<t<7.96:return
        # Before the last hand-back the reel accelerates as the path turns.
        # Add a temporary right-hand preload and a small tangential pad arc.
        goal[:3]*=1.+self.approach_load*smooth((t-6.01)/.092)*smooth((6.27-t)/.094)
        # Limit transient payout just before the last receiver closes.
        goal[:3]*=1.+self.end_pin*smooth((t-6.278)/.018)*smooth((6.354-t)/.026)
        self.right_arc+=.001*self.approach_brake*smooth((t-6.015)/.147)*smooth((6.48-t)/.242)
        if self.takeup_arc:
            # React to falling web tension before contact, while the right
            # tripod is still supporting the reel. Only adjust pad targets.
            demand=self.takeup_arc*smooth((.37-tension)/.19)*ready
            self.roll_adjust+=.002/(.018+.002)*(demand-self.roll_adjust)
            self.right_arc+=.001*self.roll_adjust*smooth((t-6.015)/.097)*smooth((6.31-t)/.13)
        goal[:3]*=1.+self.carry_squeeze*smooth((t-5.33)/.22)*smooth((5.95-t)/.2)
        # Increase right pad normal loads as the web reaction falls approaching
        # either hand-back. Let the extra load decay before the final release.
        window=sum(smooth((t-start)/.17)*smooth((start+.73-t)/.19) for start in (1.91,5.91))
        self.reserve+=.002/.030*(window*(self.regrip+self.donor*smooth((.35-tension)/.22))-self.reserve)
        goal[:3]*=1.+self.reserve
        middle=self.second*smooth((t-2.33)/.11)*smooth((2.69-t)/.12)
        goal[5]+=middle
        goal[4]-=middle
        w=smooth((t-6.22)/.15)*smooth((7.01-t)/.16)
        low=smooth((.21-tension)/.16)
        self.effort+=.002/.022*(w*self.preload*low-self.effort)
        goal[3:]*=1.+self.effort
        goal[3:]*=1.+self.tail_brake*smooth((t-6.66)/.055)*smooth((6.83-t)/.065)
        trim=self.redistribute*smooth((t-6.37)/.12)*smooth((6.75-t)/.12)
        goal[5]+=trim
        goal[4]-=trim
        self.opening=.001*self.thumb_lift_mm*smooth((t-6.675)/.097)*smooth((7.03-t)/.19)*smooth(stable[1]/.08)
        self.shift=.001*self.shift_mm*smooth((t-5.21)/.7)*smooth((6.56-t)/.42)
        # Roll the receiving tripod back slightly, then return the pads slowly.
        active=smooth((t-6.51)/.34)*smooth((7.53-t)/.60)
        rate=self.recover*low*w*min(1.,stable[1]/.05)
        self.arc+=.002*(rate-self.arc/.32)
        self.arc=min(2.5,self.arc)
        self.arc_m=(self.counter*active+self.arc)*.001
        # The last handoff slows the moving web before both pads share load.
        hold=smooth((t-6.32)/.122)*smooth((6.66-t)/.142)
        goal[:3]*=1.+self.wrap_hold*hold
        self.right_arc+=.001*self.wrap_arc*hold
        self.arc_m+=.001*self.wrap_shift*hold
        self.log.append((t+5.6,tension,self.effort,self.arc_m,self.shift,self.reserve,trim+middle))
        if t>7.9:self.arc_m=0.

    def distribute(self,ik,time_s,axis,normal,cmd):
        """Retain the linearized three-pad target, distribute the wrist rotation.

        Use only the short right counter-tilt component, when a stable receiver
        was sensed. Keep the rest of the differential IK and feedback unchanged.
        """
        if not (self.spread_wrist and 4.5<time_s<5.1 and self.pivot):
            return
        weights=np.r_[np.full(7,self.spread_wrist),np.ones(13)]
        a=ik[:20,:9]
        b=self.pivot*(normal[:3]@normal[4]-self.ratio)[:,None]*axis
        b-=self.pivot*self.tilt*np.array([0,.247,-.247])[:,None]*normal[4]
        q0=a@b.ravel()
        jac=np.linalg.pinv(a)
        change=weights*np.linalg.lstsq(jac*weights,jac@q0,rcond=1.e-9)[0]
        cmd[:20]+=change-q0

    def finger_target(self,delta):
        # Give the distal index link room to clear the rim as the palm leaves.
        # Only the angle request changes. The finger actuator still tracks by torque.
        if self.extension:delta[44]-=np.deg2rad(self.extension)
        if self.open_pip:delta[47]-=np.deg2rad(self.open_pip)
        if self.exit_index:delta[41]+=np.deg2rad(self.exit_index)
        if self.ring:delta[49]-=np.deg2rad(self.ring)
        if self.middle:delta[45]-=np.deg2rad(self.middle)

    def observe_edge(self, C, R, patch):
        # In simulation this is a geometric observation of the uncut web.
        # One measurement at 20.30 s; no extrapolation past the observed strip.
        if not self.edge_follow:
            return
        relative=(patch-C)@R
        points=relative[:,[0,5,10],:]
        delta=points[1]-points[0]
        if not np.isfinite(points).all() or np.min(abs(delta[:,2]))<1.e-8:
            return
        w=-points[0,:,2]/delta[:,2]
        if w.min()<0. or w.max()>1.:
            return
        x_mm=1000.*(points[0,:,0]+w*delta[:,0])
        # 4.80 mm weighted centreline measured on the reference cutting stroke.
        # Ignore small variations inside the normal seating range.
        offset=4.80-float(x_mm@np.array([.25,.5,.25]))
        if self.seam_pitch:
            self.seam_weight=smooth(offset/.060)
        self.edge_shift_mm=min(.52, self.edge_follow*offset*smooth((offset-.08)/.12))

    def guide_shear(self,correction,closing):
        correction[:3]+=self.seat_m*closing
        correction[1:3]-=self.handle_m*closing

    def guide_cut(self,correction,A,tangent,arm):
        # Small-angle correction at the three target pads, not at the reel.
        # Keep the last uncut edge on the positive axial side extended.
        if self.cut_angle:
            v=np.cross(A,tangent)
            correction[3:]+=self.cut_angle*np.cross(v/np.linalg.norm(v),arm)
        if self.draw_m:
            correction[3:]+=self.draw_m*tangent

    def ease_pads(self,t,state,target,dt):
        """Reduce steps from the 500 Hz grip target after load transfer starts."""
        a = self.pad_start or 6.33
        # Keep the right hand and both arm controllers on the original schedule.
        state[:36]+=dt/(.0015+dt)*(target[:36]-state[:36])
        weight=smooth((t-a)/.068)*smooth((7.32-t)/.28)
        tau=.0015+.001*self.pad_lag_ms*weight
        state[36:]+=dt/(tau+dt)*(target[36:]-state[36:])

    def steady_error(self,t,error,stable):
        """Bound corrections near the sensor resolution during steady holding.

        Called at 500 Hz. The estimator only changes the left-hand servo
        input between taking the roll and cutting. A larger error can
        bypass the lag within one update. Raw contact records are untouched.
        """
        if not self.hold_filter_ms or not 8.18<t<14.32 or stable[1]<.12:
            self.held_error=None
            return
        target=error[3:]
        if self.held_error is None:
            self.held_error=target.copy()
            return
        gain=2./(2.+self.hold_filter_ms)
        self.held_error+=gain*(target-self.held_error)
        mix=smooth((t-8.18)/.18)*smooth((14.32-t)/.36)
        # Bound the maximum lag to half a sensor increment per pad.
        target+=mix*np.clip(self.held_error-target,-.0125,.0125)

    def lead_in(self,gap_mm):
        # A shorter lead-in can leave too little web tension when the roll
        # turns into the handoff. Sample once, before the approach, so
        # crossing the threshold cannot chatter during pressure transfer.
        self.lead_fraction=smooth((16.55-gap_mm)/.030)

    def approach_clearance(self,t,gap_mm):
        # At entry to the final approach, use the measured lead-in.
        # The gap estimate at the previous tactile tick uses measured finger
        # and reel positions. No current or future contact is used.
        if abs(t-6.284)<.0001:
            self.arrival_error=np.clip((self.arrival_gate or .730)-gap_mm,0.,.080)
            # One observation on the 500 Hz feedback loop. The lead-in
            # error is measured in mm and not updated during contact.
            if self.close_gain:
                shortfall=max(0.,self.arrival_error-.034)
                self.close_mm=self.close_limit*np.tanh(self.close_gain*shortfall/self.close_limit)
            # If the roll is farther away, take up part of the remaining
            # gap and ease back before contact. All distances in mm.
            self.late_error=np.clip(gap_mm-(self.late_onset or .760),0.,.025)
        if self.late_error:
            # Unload the extra reach before contact. The actuator lag
            # allows the index to keep moving as its target recedes.
            reach=smooth((t-6.284)/.008)*smooth((6.308-.001*self.late_return_ms-t)/.015)
            if self.late_middle:
                cushion=smooth((t-6.294)/.022)*smooth((6.369-t)/.044)
                self.mid_touch+=.001*self.late_middle*self.late_error*cushion
            self.index_open-=.001*self.late_arrival*self.late_error*reach
            thumb=smooth((t-6.335)/.044)*smooth((6.458-t)/.065)
            self.soft_touch+=.001*self.late_thumb*self.late_error*thumb
        if self.arrival_error:
            shape=smooth((t-6.284)/.008)*smooth((6.325-t)/.026)
            self.index_open+=.001*self.arrival_trim*self.arrival_error*shape
            if self.close_mm:
                # Ramped relief after the receiving pad has landed.
                # Keep the normal force law and the sensed force intact.
                if self.pad_ease:
                    self.index_open+=.001*self.close_mm*self.pad_ease*smooth((t-6.298)/.009)*smooth((6.338-t)/.021)
                # Retain the approach ramp but allow the extra relief to
                # unwind earlier so the pad stays seated during handoff.
                fall=.026-.001*self.return_ms
                release=smooth((6.299+fall-t)/fall)
                rise=smooth((t-6.284-.001*self.rise_lag_ms)/.008)
                self.index_open+=.001*self.close_mm*rise*release
                if self.close_middle:
                    # Keep the donor loaded while the receiver seats the
                    # middle pad. Return continuously before thumb closure.
                    delay=.001*self.middle_lag_ms
                    share=smooth((t-6.294-delay)/(.022-delay))*smooth((6.369-t)/.044)
                    self.mid_touch+=.001*self.close_mm*self.close_middle*share
                if self.seat_follow:
                    # Offset inward sliding during load transfer. Leave the
                    # initial contact approach and friction law unchanged.
                    rise=.001*(self.seat_rise_ms or 44.)
                    earlier=.001*self.seat_recovery_ms
                    end=6.456-(.044-rise)-earlier
                    travel=smooth((t-6.318)/rise)
                    if self.seat_lead:
                        # Centre the stroke about the nominal grasp so the
                        # loaded pad need not reverse the whole excursion.
                        travel-=self.seat_lead*smooth((t-6.299)/.019)
                    seat=travel*smooth((end-t)/(.088-earlier))
                    self.left_axis+=.001*self.close_mm*self.seat_follow*seat
                    if self.seat_opposition:
                        # Approach the opposite side only after the index
                        # and middle pads have finished their approach.
                        anchor=smooth((t-6.340)/.040)*smooth((6.454-t)/.068)
                        self.soft_touch+=.001*self.close_mm*self.seat_opposition*anchor

    def guide(self,correction,A,normal):
        if self.pivot:
            # 0.247 is the 9 mm pad stagger divided by the 36.5 mm radial reach.
            correction[:3]+=self.pivot*(normal[:3]@normal[4]-self.ratio)[:,None]*A
            correction[:3]-=self.pivot*self.tilt*np.array([0,.247,-.247])[:,None]*normal[4]
        if self.exit_arc:correction[5]+=self.exit_arc*normal[5]
        if self.cushion:correction[1]+=self.cushion*normal[1]
        if self.mid_touch:correction[5]+=self.mid_touch*normal[5]
        if self.middle_axial:correction[5]+=self.middle_axial*A
        if self.soft_touch:correction[3]+=self.soft_touch*normal[3]
        if self.shear_relief:
            correction[3:]+=self.shear_relief*np.array([-.018,-.105,.123])[:,None]*.001*np.cross(A,normal[3:])
        if self.thumb_open:correction[0]+=self.thumb_open*normal[0]
        if self.seat and (self.place_rise or self.place_trim):
            correction[3:,1]+=self.place_trim*self.seat
            correction[3:,2]+=self.place_rise*self.seat
        if self.level:
            # Roll the tripod slightly toward vertical as it approaches the table.
            # This is a rotational target for the fingers, never the object state.
            arm=np.array([.038,.047,.029])[:,None]*A+.0365*normal[3:]
            correction[3:]+=np.cross(np.array([self.level,0.,0.]),arm)
        if self.set_open:correction[3]+=self.set_open*normal[3]
        if self.index_open:correction[4]+=self.index_open*normal[4]
        if self.left_axis:correction[4]+=self.left_axis*A
        if self.right_arc:correction[:3]-=self.right_arc*np.cross(A,normal[:3])
        if self.arc_m or self.last_arc:correction[3:]-=(self.arc_m+self.last_arc)*np.cross(A,normal[3:])
        if self.shift:correction[1]+=self.shift*A
        if self.index_axis:correction[1]+=self.index_axis*A
        if self.brace_arc:
            correction[1]+=self.brace_arc*np.cross(A,normal[1])
            correction[2]-=self.brace_arc*np.cross(A,normal[2])
        if self.brace_shift_now:correction[2]+=self.brace_shift_now*A
        if self.brace_tip_now:correction[0]+=self.brace_tip_now*A
        if self.opening:correction[0]+=self.opening*normal[0]
        if self.align:
            correction[1]+=self.align*A
            correction[2]-=self.spread_ratio*self.align*A

    def approach_target(self,state,command,dt,t):
        """Extend the command time constant only for opening the left index and middle."""
        u=t-(10.451 if t>=9. else 6.461)
        if not 0.<u<.204:
            state+=dt/(.0015+dt)*(command-state)
            return
        extra=.001*self.open_lag_ms*smooth(u/.016)*smooth((.204-u)/.102)
        delta=dt/(.0015+dt)*(command-state)
        delta[41:49]*=(.0015+dt)/(.0015+dt+extra)
        state+=delta

    def export(self):
        return dict(**self.opts,receiver_log=np.asarray(self.log))
