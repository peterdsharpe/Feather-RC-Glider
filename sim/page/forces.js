// The card of the forces' view: what is shown along the span and on the surface, its scales and colors, and the numbers that matter. It extends the flight of flight.js;
// the module draws the rest (sim/app/src/forces.rs).
'use strict';
(function () {
  const { Flight } = window.FeatherSimulator, { fix, signed } = window.FeatherParts;
  const ALONG = [['', 'None'], ['lift', 'Lift', 'The force on each strip of the wing and the tail, and on the pod and boom, for each meter of length. The curtain points the way that the force pushes'], ['profile', 'Profile drag', 'The drag of the wing’s and tail’s own sections: the air’s friction, and the pressure behind what it does not follow. The curtain goes back from the rear edge, and down from the pod and the boom, where the folded propeller and the cooling air stand out'], ['induced', 'Induced drag', 'The price of lift: the wing leaves air sinking behind it, and flies in that, so its lift tilts back. The curtain goes back from the rear edge']];
  const WALL = [['', 'None'], ['pressure', 'Pressure', 'How far the air’s pressure on the surface is above or below that of the air around. Blue sucks, orange pushes. On the pod and the boom it is an estimate'], ['shear', 'Friction', 'How hard the air rubs along the surface (wall shear stress). Where it is pink, the air at the surface runs forward: the flow has come off there. In a good glide that is a narrow bubble, behind which it lies on again. On the pod and the boom it is an estimate'], ['stall', 'Stall', 'Where the flow has come off for good, up to the rear edge. Some of that at the rear is usual in slow flight. As it spreads forward, lift is lost: the stall']];
  const seg = (name, list, now) => `<span class="seg" role="group">${list.map(([v, text, what]) => `<button type="button" data-${name}="${v}" aria-pressed="${v === now}" ${what ? `data-tip="${text}|${what}."` : ''}>${text}</button>`).join('')}</span>`;
  const row = (name, key, what) => `<tr data-tip="${name}|${what}"><th>${name}</th><td data-n="${key}"></td></tr>`;

  Object.assign(Flight.prototype, {
    // The two choices: on the card, and in the options, where a small screen has no card
    forcesChoices() { return `<div class="of">Along the span ${seg('along', ALONG, this.prefs.along)}</div><div class="of">On the surface ${seg('wall', WALL, this.prefs.wall)}</div>`; },
    forcesCard(on) {
      const { box, prefs } = this;
      this.tip(null); // Not of a card that has gone
      if (this.forced) this.forced.remove();
      this.forced = null;
      if (!this.choosing) {
        this.choosing = true;
        box.addEventListener('click', e => {
          const q = (e.target.closest('button') || e.target).dataset, name = 'along' in q ? 'along' : 'wall' in q ? 'wall' : null;
          if (!name) return;
          prefs[name] = q[name];
          this.save();
          box.querySelectorAll(`[data-${name}]`).forEach(b => b.setAttribute('aria-pressed', b.dataset[name] === q[name]));
          this.sim.set_forces(prefs.along, prefs.wall);
        }, { signal: this.off.signal });
      }
      if (!on) return;
      this.sim.set_forces(prefs.along, prefs.wall);
      const el = this.forced = document.createElement('div');
      el.className = 'glass forces';
      el.innerHTML = `<button type="button" class="close" data-do="forces" title="Key F">Close</button><h3>Forces</h3>${this.forcesChoices().replace('</div><div', '<small data-curtain></small></div><div')}<div data-colors></div>
        <p class="wait">They show once Feather flies.</p><div class="flies"><table><tr><th colspan="2">Lift [mN]</th><th colspan="2">Drag [mN]</th></tr></table><div class="two"><table>${row('Wing', 'l0', 'What the wing carries. 1 mN is the weight of a tenth of a gram.')}${row('Tail', 'l1', 'Below zero it pushes down: that holds the nose up against the weight, which is ahead of the wing’s lift.')}${row('Body', 'l2', 'Of the pod and the boom: nearly nothing.')}${row('Weight', 'w', 'The white arrow.')}</table>
        <table>${row('Wing’s sections', 'd0', 'Profile drag: friction on the skin, and the pressure behind what the air does not follow.')}${row('Wing’s lift', 'd1', 'Induced drag: the lift tilts back, as the wing flies in the sinking air that it leaves. With the motor on, the propeller’s stream changes it too.')}${row('Tail', 'd2', 'All of its drag.')}${row('Pod, boom', 'd3', 'Friction on them, and the small parts that stand in the air.')}</table></div>
        <p data-tip="Center of gravity|The black and white disk. The ring behind it is the neutral point: where the lift that a small gust adds acts. As long as it is behind, a gust from below lowers the nose, and the airplane steadies itself. The share is of the wing’s mean width, front to back.">Center of gravity <b data-n="m"></b> ahead of the neutral point</p></div>`;
      this.over.append(el);
      this.eased = {};
      this.tellForces();
    },
    tellForces() {
      const el = this.forced, hand = this.ready, t = JSON.parse(this.sim.forces());
      this.sim.show('forces', !hand); // In the hand it does not fly, as the instruments have it
      // Between what is asked at the top and the sticks at the bottom
      const top = this.tellBox.offsetTop + this.tellBox.offsetHeight + (this.tellBox.offsetHeight ? 6 : 0), sticks = this.$('.sticks');
      el.style.top = `${top}px`;
      el.style.maxHeight = `${(sticks.offsetHeight ? sticks.offsetTop : this.stage.clientHeight) - top - 6}px`;
      el.classList.toggle('waits', hand || !t);
      if (hand || !t) return;
      const ease = (k, v) => (this.eased[k] = this.eased[k] == null ? v : this.eased[k] + 0.3 * (v - this.eased[k])), say = (k, text) => { const q = el.querySelector(`[data-n=${k}]`); if (q.textContent !== text) q.textContent = text; };
      t.lifts.forEach((v, k) => say(`l${k}`, signed(1000 * ease(`l${k}`, v), 0)));
      t.drags.forEach((v, k) => say(`d${k}`, fix(1000 * ease(`d${k}`, v), 1)));
      say('w', fix(1000 * t.weight, 0));
      say('m', `${fix(100 * t.margin, 0)}%`);
      const curtain = t.curtain && this.prefs.along ? `10 cm of the curtain: ${t.curtain < 0.1 ? `${fix(1000 * t.curtain, t.curtain < 0.01 ? 1 : 0)} mN` : `${fix(t.curtain, 1)} N`} on each meter` : '';
      if (curtain !== this.curtained) el.querySelector('[data-curtain]').textContent = this.curtained = curtain;
      const key = JSON.stringify(t.wall);
      if (key === this.colored && el.querySelector('[data-colors]').innerHTML) return;
      this.colored = key;
      const [low, high, stops] = t.wall || [], much = v => (high >= 1 ? fix(v, high < 10 && v % 1 ? 1 : 0) : fix(1000 * v, 0)), unit = high >= 1 ? 'Pa' : 'mPa', zero = 100 * -low / (high - low), ends = (stops || '').match(/rgb\([^)]*\)/g);
      el.querySelector('[data-colors]').innerHTML = !t.wall ? '' : this.prefs.wall === 'stall' ? `<div class="ends"><i style="background:${ends[0]}"></i>follows the surface <i style="background:${ends.at(-1)}"></i>has come off</div>`
        : `<div class="colors" style="background: linear-gradient(90deg, ${stops})"></div><div class="marks"><span>${low < 0 ? '−' : ''}${much(-low)}</span><span style="left:${zero}%">0</span>${[0.25, 0.5, 0.75].filter(f => this.prefs.wall === 'shear' && f !== 0.25 && f !== 0.75).map(f => `<span style="left:${zero + f * (100 - zero)}%">${much(f * high)}</span>`).join('')}<span>${much(high)} ${unit}</span></div><small>${this.prefs.wall === 'pressure' ? 'sucks · as the air around · pushes' : 'pink: the air at the surface runs forward'}</small>`;
    },
  });
})();
