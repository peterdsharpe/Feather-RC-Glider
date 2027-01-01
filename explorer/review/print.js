// index.html#print: the design tabs one after another as one document, every fold open, which make_review_pdf.py prints to design-review.pdf
(function () {
  'use strict';
  const { kit, pk, TABS, tabLink, link, sheet } = window.Review, { $, esc } = kit;
  const PARTS = ['design', 'aerodynamics', 'performance', 'steady', 'strength', 'propulsion', 'masshours', 'assumptions'].filter(id => TABS[id]);
  const title = id => $(`[aria-controls=${id}]`).textContent;
  const SITE = 'https://peterdsharpe.github.io/Feather-RC-Glider/';
  window.Review.print = () => {
    document.documentElement.classList.add('print');
    const main = $('main'), file = pk.sheets[0][0];
    document.querySelectorAll('[role=tabpanel]').forEach(q => { if (!PARTS.includes(q.id)) q.remove(); });
    $('h1').textContent = 'Feather: design review';
    const top = document.createElement('div');
    top.innerHTML = `<p>The design tabs of <a href="${SITE}">the airplane’s page</a> as one document, every fold open. To build it: <a href="${SITE}#tab=build">the steps</a>, and the drawings in <a href="${SITE}drawings/drawings.pdf">drawings.pdf</a>.</p><ol class="contents">${PARTS.map(id => `<li><a href="#${id}">${title(id)}</a></li>`).join('')}</ol><img class="sheet" src="${file}" alt="The airplane on one page: three views, the airfoil, and the main numbers">`;
    main.insertBefore(top, document.getElementById(PARTS[0]));
    PARTS.forEach(id => {
      const el = document.getElementById(id);
      main.insertBefore(el, $('#foot'));
      el.hidden = false;
      window.Explorer.shown(id);
      el.insertAdjacentHTML('afterbegin', `<h1 class="part">${title(id)}</h1>`);
    });
    const open = () => document.querySelectorAll('details:not([open])').forEach(q => { q.open = true; });
    open();
    // A fold draws what it holds as it opens, folds of its own among it. Links inside the document stay in it; the others go to the page
    setTimeout(open, 1500);
    setTimeout(() => {
      open();
      document.querySelectorAll('a[href]').forEach(a => {
        const q = a.getAttribute('href'), to = q.startsWith('#tab=') && new URLSearchParams(q.slice(1));
        if (to) a.setAttribute('href', document.getElementById(to.get('at') || to.get('tab')) ? `#${to.get('at') || to.get('tab')}` : SITE + q);
        else if (!/^(https?:|#)/.test(q)) a.setAttribute('href', SITE + q);
      });
    }, 4000);
  };
})();
