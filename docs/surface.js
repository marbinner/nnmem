// Decorative parameterized surfaces. These points are not experiment data.
(() => {
  const canvas = document.querySelector('#surface');
  const ctx = canvas.getContext('2d');
  const button = document.querySelector('#motion');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  let running = !reduced.matches, visible = false, frame = 0, t = 0, last = 0;
  let width, height;
  const {cos, sin, exp} = Math;
  function draw() {
    ctx.clearRect(0, 0, width, height);
    const scale = Math.min(1.15, width / 660);
    ctx.save();
    ctx.globalCompositeOperation = 'lighter';
    for (let layer = 0; layer < 2; layer++) {
      const gradient = ctx.createLinearGradient(.05 * width, 0, .97 * width, 0);
      const colors = layer ? ['#287691','#43e3cb','#59ffcc','#389caf'] :
                             ['#284974','#617ae2','#9975fc','#b199ff'];
      colors.forEach((c,i) => gradient.addColorStop(i/3,c));
      ctx.fillStyle = gradient;
      const rows = width < 500 ? 45 : 64, cols = width < 500 ? 125 : 182;
      for (let j = 0; j <= rows; j++) {
        const z = j / rows - .5;
        const a = 1 - Math.pow(z*2, 4);
        for (let i = 0; i <= cols; i++) {
          const u = i / cols;
          const x = u + .17 * z;
          const h = layer ?
            .53 + .10*sin(10*u + 3*z + t) - .31 * exp(-((u - .58 + z*.26 + .04*sin(t))**2)/.027)
            + .07*cos(15*u - 5*z + t) + .23*z :
            .58 + .10*cos(11*u + 4*z + t*.82) + .21*exp(-((u-.47+.05*cos(t)+z*.32)**2)/.026)
            - .21*exp(-((u-.77+z*.18)**2)/.028) + .31*z;
          const fade = Math.min(1, Math.max(0, (x-.017)*4), Math.max(0,(1-x)*6));
          const size = scale*(1.2 + .7*(.5+z) + .35*cos(u*14+z*11+t));
          ctx.globalAlpha = fade * (.25+.64*a) * (.74 + .24*sin(i*.7 + j*5)) * (layer ? .95 : .84);
          ctx.fillRect(x*width, (.06+.87*h)*height, size, size);
        }
      }
    }
    ctx.restore();
  }
  function animate(now) {
    if (now - last > 44) {
      t += Math.min(70,now-last)*.00037;
      last = now;
      draw();
    }
    frame = requestAnimationFrame(animate);
  }
  function update() {
    cancelAnimationFrame(frame);
    if (running && visible && !document.hidden) frame = requestAnimationFrame(animate);
    button.title = running ? 'Pause animation' : 'Play animation';
    button.setAttribute('aria-label',button.title);
    button.querySelector('path').setAttribute('d',running ? 'M4 3v8M10 3v8' : 'M4 2l7 5-7 5Z');
  }
  button.addEventListener('click', () => {running = !running; update()});
  reduced.addEventListener('change', () => {running = !reduced.matches; update()});
  document.addEventListener('visibilitychange', update);
  new IntersectionObserver(([e]) => {visible=e.isIntersecting; update()}).observe(canvas);
  new ResizeObserver(() => {
    const dpr = Math.min(2, devicePixelRatio);
    width = canvas.clientWidth;
    height = canvas.clientHeight;
    canvas.width = width*dpr;
    canvas.height = height*dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    draw();
  }).observe(canvas);
})();
