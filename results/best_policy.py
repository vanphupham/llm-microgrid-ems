def policy(obs):
    """Effective logic of the best LLM + GFO policy, ES with violation penalty (dead code removed)."""
    hour, soc, net = obs["hour"], obs["soc"], obs["net_load"]
    peak = (7.011 <= hour <= 10.448) or (16.175 <= hour <= 20.534)
    # DG covers the net load only in the expensive hours
    p_dg = min(max(net, 0), 149.997) if peak else 0.0
    if soc < 0.3129:                     # low SOC: charge
        p_bat = min(max(net - p_dg, -60.68), 0)
    elif soc > 0.8315:                   # high SOC: discharge
        p_bat = min(max(net - p_dg - 27.658, 0), 60.68)
    elif obs["pv"] + obs["wind"] > obs["load"] * 0.393:   # store
        p_bat = min(max(net - p_dg + 2.791, -60.68), 0)
    else:                                # discharge
        p_bat = min(max(net - p_dg - 2.423, 0), 60.68)
    return p_bat, p_dg
