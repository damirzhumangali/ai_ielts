import * as THREE from './three.module.js';

// Everything visible is geometry, including the reflected studio lighting.
function roundedShape(w, h, r) {
  const s = new THREE.Shape(), x = -w / 2, y = -h / 2;
  s.moveTo(x + r, y); s.lineTo(x + w - r, y);
  s.quadraticCurveTo(x + w, y, x + w, y + r); s.lineTo(x + w, y + h - r);
  s.quadraticCurveTo(x + w, y + h, x + w - r, y + h); s.lineTo(x + r, y + h);
  s.quadraticCurveTo(x, y + h, x, y + h - r); s.lineTo(x, y + r);
  s.quadraticCurveTo(x, y, x + r, y); return s;
}
function polygon(points) {
  const s = new THREE.Shape(); points.forEach(([x, y], i) => i ? s.lineTo(x, y) : s.moveTo(x, y));
  s.closePath(); return s;
}
const vec = a => new THREE.Vector3(...a);
const damp = (a, b, speed, dt) => THREE.MathUtils.lerp(a, b, 1 - Math.exp(-speed * dt));

export class SamAvatar3D {
  constructor(host) {
    this.host = host;
    this.geometries = new Set(); this.materials = new Set();
    this.scene = new THREE.Scene();
    this.renderer = new THREE.WebGLRenderer({alpha: true, antialias: true, powerPreference: 'low-power'});
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.7));
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.domElement.className = 'sam-3d-canvas';
    this.renderer.domElement.setAttribute('aria-hidden', 'true');
    this.camera = new THREE.PerspectiveCamera(32, 1, .1, 50);
    this.camera.position.set(4.4, 2.5, 13);
    this.camera.lookAt(0, .85, 0);
    this.model = new THREE.Group(); this.scene.add(this.model);
    this.motion = {speaking: 0, audio: 0, listen: 0, tilt: 0, x: 0, y: 0};
    this.reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
    this.time = 0; this.last = 0; this.frame = 0; this.visible = true;
    this.makeLights(); this.makeMaterials(); this.makeBody(); this.makeHead(); this.makeHalo();
    host.replaceChildren(this.renderer.domElement);
    host.dataset.renderer = 'webgl';
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(host);
    this.intersectionObserver = new IntersectionObserver(entries => {
      this.visible = entries[0].isIntersecting;
      this.visible ? this.resume() : this.pause();
    });
    this.intersectionObserver.observe(host);
    this.onVisibility = () => document.hidden ? this.pause() : this.resume();
    document.addEventListener('visibilitychange', this.onVisibility);
    this.resize(); this.resume();
  }

  material(options) {
    const m = new THREE.MeshPhysicalMaterial(options); this.materials.add(m); return m;
  }
  mesh(geometry, material, parent = this.model) {
    this.geometries.add(geometry);
    const mesh = new THREE.Mesh(geometry, material);
    mesh.castShadow = true; mesh.receiveShadow = true; parent.add(mesh); return mesh;
  }
  extrude(shape, depth, bevel, material, parent) {
    const g = new THREE.ExtrudeGeometry(shape, {depth, bevelEnabled: bevel > 0,
      bevelThickness: bevel, bevelSize: bevel, bevelSegments: 5, curveSegments: 24, steps: 1});
    g.translate(0, 0, -depth / 2);
    return this.mesh(g, material, parent);
  }
  box(w, h, depth, r, material, parent) {
    return this.extrude(roundedShape(w, h, r), depth, Math.min(r * .4, .09), material, parent);
  }
  tube(points, radius, material, parent = this.model) {
    const curve = new THREE.CatmullRomCurve3(points.map(vec));
    return this.mesh(new THREE.TubeGeometry(curve, 48, radius, 8, false), material, parent);
  }
  makeLights() {
    this.scene.add(new THREE.HemisphereLight(0xc9dfff, 0x080b19, 1.1));
    const key = new THREE.DirectionalLight(0xe1e7ff, 4);
    key.position.set(-4, 7, 6); key.castShadow = true;
    key.shadow.mapSize.set(1024, 1024);
    Object.assign(key.shadow.camera, {left: -4, right: 4, top: 6, bottom: -4, near: .5, far: 20});
    key.shadow.normalBias = .025; this.scene.add(key);
    const rim = new THREE.DirectionalLight(0x007bff, 5); rim.position.set(4, 2, -4); this.scene.add(rim);
    const fill = new THREE.DirectionalLight(0x5e91ff, 1.2); fill.position.set(5, 1, 5); this.scene.add(fill);
    // Mesh panels in a temporary room supply real metallic reflections, with no image assets.
    const studio = new THREE.Scene();
    const room = new THREE.Mesh(new THREE.BoxGeometry(30, 30, 30), new THREE.MeshBasicMaterial({color: 0x182131, side: THREE.BackSide}));
    studio.add(room);
    [[-5, 6, 6, 6, 3, 0xdce8ff, 3], [6, 2, -4, 3, 8, 0x006dff, 4], [1, 7, -1, 8, 2, 0xffffff, 2]].forEach(([x,y,z,w,h,color,power]) => {
      const panel = new THREE.Mesh(new THREE.PlaneGeometry(w,h), new THREE.MeshBasicMaterial({color: new THREE.Color(color).multiplyScalar(power), side: THREE.DoubleSide}));
      panel.position.set(x,y,z); panel.lookAt(0,0,0); studio.add(panel);
    });
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.environment = pmrem.fromScene(studio, .04);
    this.scene.environment = this.environment.texture;
    studio.traverse(o => { o.geometry?.dispose(); o.material?.dispose(); }); pmrem.dispose();
  }
  makeMaterials() {
    this.silver = this.material({color: 0x8998bd, metalness: .82, roughness: .25, clearcoat: .7});
    this.edge = this.material({color: 0x34476c, metalness: .8, roughness: .32});
    this.darkMetal = this.material({color: 0x111a2b, metalness: .75, roughness: .3});
    this.fabric = this.material({color: 0x101522, metalness: .07, roughness: .76});
    this.fold = this.material({color: 0x192233, metalness: .12, roughness: .65});
    this.black = this.material({color: 0x02050a, metalness: .25, roughness: .4});
    this.glass = this.material({color: 0x01030a, metalness: .36, roughness: .15, clearcoat: 1, clearcoatRoughness: .08});
    this.blue = this.material({color: 0x009dff, emissive: 0x007cff, emissiveIntensity: 2.2, metalness: .3, roughness: .25});
    this.eyeMaterial = this.material({color: 0x38dcff, emissive: 0x00bfff, emissiveIntensity: 3.1, roughness: .25});
    this.haloMaterial = this.material({color: 0x0046cd, emissive: 0x005fff, emissiveIntensity: 1.3});
  }
  makeBody() {
    const body = this.extrude(polygon([[-.8,.58],[-1.25,.3],[-1.13,-.8],[-1.22,-1.95],[-.48,-2.1],[0,-1.96],[.6,-2.1],[1.22,-1.95],[1.13,-.7],[1.25,.3],[.8,.58]]), .82, .14, this.fabric);
    body.position.z = -.25;
    this.tube([[.05,.52,.29],[.08,-.7,.34],[.13,-1.98,.31],[.97,-1.9,.25]], .018, this.blue);
    this.tube([[-.13,.48,.29],[-.14,-.7,.34],[-.19,-1.97,.31],[-1.05,-1.9,.25]], .012, this.edge);
    [[[-1,-1.2],[-.3,-1.6],[-.3,-1.9],[-1.02,-1.7]],[[.37,-1.5],[.99,-1.23],[1.04,-1.8],[.4,-1.9]]].forEach(points => {
      const panel = this.extrude(polygon(points), .025, .02, this.fold); panel.position.z = .24;
    });
    // A deep open hood wraps around a separate neck; raised lapels cast shadows on the chest.
    const hood = this.mesh(new THREE.TorusGeometry(.93,.22,12,48,Math.PI*1.2), this.fabric);
    hood.position.set(0,.49,-.19); hood.rotation.set(1.2,0,-.31); hood.scale.set(1.3,1,.82);
    this.tube([[-1.17,.55,-.16],[-.79,.83,-.56],[0,.94,-.62],[.85,.82,-.49],[1.17,.55,-.16]], .025, this.blue);
    [[[-1.16,.55],[-.59,.7],[-.14,.2],[-.48,-.22],[-.93,-.12]],[[1.16,.55],[.59,.7],[.14,.2],[.48,-.22],[.93,-.12]]].forEach(points => {
      const lapel = this.extrude(polygon(points), .12, .06, this.fabric); lapel.position.z = .33; lapel.rotation.x = -.17;
    });
    const neck = this.mesh(new THREE.CylinderGeometry(.31,.38,.6,24),this.darkMetal); neck.position.set(0,.96,-.07);
    const badge = this.mesh(new THREE.TorusGeometry(.16,.025,10,32),this.blue); badge.position.set(.78,.05,.38);
    const badgeCore = this.mesh(new THREE.CylinderGeometry(.053,.053,.025,6),this.eyeMaterial); badgeCore.rotation.x = Math.PI/2; badgeCore.position.set(.78,.05,.39);
    this.backArm = this.makeArm([-1.23,.35,-.03],[-1.53,-.86,.35],[.65,-.46,.78],-1);
    this.frontArm = this.makeArm([1.24,.35,-.03],[1.5,-.95,.45],[-.65,-.72,1.1],1);
  }
  makeArm(shoulder, elbow, wrist, side) {
    const arm = new THREE.Group(); arm.position.copy(vec(shoulder)); this.model.add(arm);
    const a = new THREE.Vector3(), b = vec(elbow).sub(vec(shoulder)), c = vec(wrist).sub(vec(shoulder));
    const sleeve = (start, end, radius) => {
      const length = start.distanceTo(end);
      const contour = [[0,0],[.12,.8],[.28,1],[.6,.99],[.88,.83],[1,0]].map(([y,r]) => new THREE.Vector2(r*radius, y*length));
      const part = this.mesh(new THREE.LatheGeometry(contour,32), this.fabric, arm);
      part.position.copy(start); part.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0),end.clone().sub(start).normalize()); return part;
    };
    sleeve(a,b,.37); sleeve(b,c,.33);
    const cap = this.mesh(new THREE.SphereGeometry(.39,24,16),this.darkMetal,arm); cap.scale.set(1,1.08,.94);
    const plate = this.extrude(polygon([[-.27,.21],[.13,.29],[.33,.04],[.22,-.28],[-.19,-.31],[-.34,-.1]]),.09,.04,this.edge,arm);
    plate.position.set(side*.06,-.05,.3); plate.rotation.z = side*.24;
    this.tube([[side*.22,.13,.36],[side*.31,-.03,.37],[side*.25,-.2,.36]],.022,this.blue,arm);
    // Cuffs and articulated gloves remain separate from the soft sleeves.
    const direction = c.clone().sub(b).normalize();
    const cuffCenter = c.clone().addScaledVector(direction,-.35);
    const cuff = this.mesh(new THREE.CylinderGeometry(.28,.3,.3,24),this.silver,arm);
    cuff.position.copy(cuffCenter); cuff.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0),direction);
    const seam = this.mesh(new THREE.TorusGeometry(.286,.012,8,32),this.blue,arm);
    seam.position.copy(cuffCenter).addScaledVector(direction,-.13); seam.quaternion.setFromUnitVectors(new THREE.Vector3(0,0,1),direction);
    const hand = new THREE.Group(); hand.position.copy(c); hand.quaternion.copy(cuff.quaternion); arm.add(hand);
    const palm = this.box(.42,.32,.23,.07,this.darkMetal,hand); palm.position.y = -.05;
    for(let i=0;i<4;i++) {
      const finger = this.box(.09,.25,.18,.028,this.edge,hand); finger.position.set((i-1.5)*.1,.13,.025); finger.rotation.x = -.25;
    }
    return arm;
  }
  makeHead() {
    this.headPivot = new THREE.Group(); this.headPivot.position.set(0,.98,-.05); this.model.add(this.headPivot);
    const head = new THREE.Group(); head.position.y = 1.06; head.rotation.set(0,-.12,.1); this.headPivot.add(head);
    const shell = this.box(3.35,2.2,.92,.36,this.darkMetal,head); shell.position.z = -.12;
    const frameShape = roundedShape(3.4,2.28,.38);
    frameShape.holes.push(new THREE.Path(roundedShape(2.94,1.86,.29).getPoints(32).reverse()));
    const frame = this.extrude(frameShape,.38,.1,this.silver,head); frame.position.z = .45;
    const bezelShape = roundedShape(3.02,1.94,.3);
    bezelShape.holes.push(new THREE.Path(roundedShape(2.82,1.75,.28).getPoints(32).reverse()));
    const bezel = this.extrude(bezelShape,.09,.025,this.black,head); bezel.position.z = .59;
    const visor = this.box(2.84,1.77,.08,.29,this.glass,head); visor.position.z = .55;
    const outline = roundedShape(3.39,2.26,.38).getPoints(64).map(p=>[p.x,p.y,.13]);
    this.tube(outline,.018,this.blue,head);
    for (const side of [-1,1]) {
      const ear = new THREE.Group(); ear.position.set(side*1.79,-.05,-.02); head.add(ear);
      [[.65,.24,0,this.black],[.55,.25,side*.12,this.silver],[.46,.3,side*.27,this.darkMetal]].forEach(([radius,height,x,material]) => {
        const disk = this.mesh(new THREE.CylinderGeometry(radius,radius,height,48),material,ear);
        disk.rotation.z = Math.PI/2; disk.position.x = x;
      });
      const ring = this.mesh(new THREE.TorusGeometry(.43,.043,12,48),this.blue,ear);
      ring.rotation.y = Math.PI/2; ring.position.x = side*.43;
      const center = this.mesh(new THREE.CylinderGeometry(.355,.355,.06,40),this.darkMetal,ear);
      center.rotation.z = Math.PI/2; center.position.x = side*.45;
      for(const y of [-.37,.37]) {
        const screw = this.mesh(new THREE.CylinderGeometry(.035,.035,.015,12),this.darkMetal,head);
        screw.rotation.x = Math.PI/2; screw.position.set(side*1.57,y,.7);
      }
    }
    this.tube([[.48,1.1,-.2],[.55,1.38,-.2],[.78,1.97,-.2]],.085,this.darkMetal,head);
    this.tube([[.54,1.14,-.13],[.62,1.43,-.13],[.8,1.93,-.13]],.017,this.blue,head);
    const beacon = this.box(.21,.46,.15,.025,this.blue,head); beacon.position.set(.89,2.09,-.15); beacon.rotation.z = -.55;
    this.gaze = new THREE.Group(); head.add(this.gaze); this.eyes = [];
    for(const side of [-1,1]) {
      const eye = new THREE.Group(); eye.position.set(side*.72,-.22,.73); eye.scale.x = -side; this.gaze.add(eye); this.eyes.push(eye);
      const shape = new THREE.Shape(); shape.moveTo(-.55,.18); shape.lineTo(.49,-.06); shape.quadraticCurveTo(-.3,-.37,-.55,.18);
      this.extrude(shape,.016,.006,this.eyeMaterial,eye);
      for(const [scale,opacity] of [[1.07,.10],[1.15,.045],[1.25,.018]]) {
        const material = new THREE.MeshBasicMaterial({color:0x00aaff,transparent:true,opacity,blending:THREE.AdditiveBlending,depthWrite:false}); this.materials.add(material);
        const glow = this.mesh(new THREE.ShapeGeometry(shape,24),material,eye); glow.scale.setScalar(scale); glow.position.z = .02; glow.castShadow = false;
      }
    }
  }
  makeHalo() {
    const halo = this.mesh(new THREE.TorusGeometry(2.14,.014,8,128,Math.PI*1.85),this.haloMaterial);
    halo.position.set(0,1.75,-1.05); halo.rotation.set(0,-.1,-.85); halo.castShadow = false;
  }
  resize() {
    const {width,height} = this.host.getBoundingClientRect();
    if(!width || !height) { this.pause(); return; }
    this.renderer.setSize(width,height,false); this.camera.aspect = width/height; this.camera.updateProjectionMatrix(); this.resume();
  }
  animate = now => {
    this.frame = 0;
    if (!this.host.isConnected || document.hidden || !this.visible) return;
    const dt = Math.min((now-(this.last || now))/1000,.05); this.last = now; this.time += dt;
    const t = this.time, m = this.motion, phase = this.host.dataset.phase, reduced = this.reducedMotion.matches;
    m.speaking = damp(m.speaking,phase === 'speaking' ? 1 : 0,3,dt);
    m.audio = damp(m.audio,this.host.speechLevel || 0,7,dt);
    m.listen = damp(m.listen,this.host.listenLevel || 0,5,dt);
    m.tilt = damp(m.tilt,['listening','hearing'].includes(phase) ? -.07 : phase === 'thinking' ? .05 : 0,3,dt);
    m.x = damp(m.x,this.host.lookX || 0,3,dt); m.y = damp(m.y,this.host.lookY || 0,3,dt);
    const active = reduced ? 0 : m.speaking*(.25 + m.audio*.75);
    this.model.position.y = reduced ? 0 : Math.sin(t*1.25)*.012;
    this.headPivot.rotation.set(reduced ? 0 : Math.sin(t*2.4)*.025*active+m.y*.015,
      reduced ? 0 : Math.sin(t*1.45)*.08*active+m.x*.035,
      reduced ? 0 : Math.sin(t*1.8)*.025*active+m.tilt);
    this.frontArm.rotation.z = active*(.03 + Math.sin(t*1.65)*.05);
    this.frontArm.rotation.x = Math.sin(t*1.2)*.025*active;
    this.backArm.rotation.z = -active*(.02 + Math.sin(t*1.3+.9)*.024);
    this.gaze.position.set(reduced ? 0 : m.x*.035+Math.sin(t*.7)*.01, reduced ? 0 : -m.y*.025,0);
    const blinkTime = t % 6.4, blink = !reduced && blinkTime>5.9 && blinkTime<6.16 ? 1-.92*Math.sin((blinkTime-5.9)/.26*Math.PI) : 1;
    this.eyes.forEach(eye=>eye.scale.y=blink);
    const angry = this.host.dataset.tone === 'angry';
    this.eyeMaterial.color.setHex(angry ? 0xff493d : 0x38dcff);
    this.eyeMaterial.emissive.setHex(angry ? 0xff1909 : 0x00bfff);
    this.eyeMaterial.emissiveIntensity = 2.8+m.audio*.8+m.listen*.3;
    this.blue.emissive.setHex(angry ? 0xc61708 : 0x007cff);
    this.haloMaterial.emissive.setHex(angry ? 0xb81405 : 0x005fff);
    this.renderer.render(this.scene,this.camera);
    this.frame = requestAnimationFrame(this.animate);
  };
  resume() {
    if(!this.frame && !document.hidden && this.visible) { this.last = 0; this.frame = requestAnimationFrame(this.animate); }
  }
  pause() { cancelAnimationFrame(this.frame); this.frame = 0; this.last = 0; }
  dispose() {
    this.pause(); this.resizeObserver.disconnect(); this.intersectionObserver.disconnect();
    document.removeEventListener('visibilitychange',this.onVisibility);
    this.geometries.forEach(g=>g.dispose()); this.materials.forEach(m=>m.dispose());
    this.environment.dispose(); this.renderer.dispose(); this.renderer.forceContextLoss();
  }
}
