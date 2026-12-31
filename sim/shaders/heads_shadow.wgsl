@vertex fn vs(h: Head) -> @builtin(position) vec4f { return to_cascade(h.at.xyz + head_turn(h) * h.p * h.at.w); }
