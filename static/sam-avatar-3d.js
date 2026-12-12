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
function helmetOutline() {
  const corners = [[-1,-.58],[-.7,-1],[.66,-1],[1,-.57],[1,.55],[.7,1],[-.7,1],[-1,.55]];
  const s = new THREE.Shape(), amount = .15;
  corners.forEach((p,i) => {
    const prev = corners[(i+7)%8], next = corners[(i+1)%8];
    const a = [p[0]+(prev[0]-p[0])*amount,p[1]+(prev[1]-p[1])*amount];
    const b = [p[0]+(next[0]-p[0])*amount,p[1]+(next[1]-p[1])*amount];
    if(i === 0) s.moveTo(...a); else s.lineTo(...a);
    s.quadraticCurveTo(...p,...b);
  });
  s.closePath(); return s;
}
const vec = a => new THREE.Vector3(...a);
const damp = (a, b, speed, dt) => THREE.MathUtils.lerp(a, b, 1 - Math.exp(-speed * dt));

export class SamAvatar3D {
  constructor(host) {
    this.host = host;
    this.geometries = new Set(); this.materials = new Set(); this.skeletons = [];
    this.scene = new THREE.Scene();
    this.renderer = new THREE.WebGLRenderer({alpha: true, antialias: true, powerPreference: 'low-power'});
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.7));
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.info.autoReset = false;
    this.renderer.domElement.className = 'sam-3d-canvas';
    this.renderer.domElement.setAttribute('aria-hidden', 'true');
    this.camera = new THREE.PerspectiveCamera(32, 1, .1, 50);
    this.camera.position.set(4.1, 2.15, 12.7);
    this.camera.lookAt(0, .45, 0);
    this.model = new THREE.Group(); this.scene.add(this.model);
    this.motion = {speaking: 0, audio: 0, listen: 0, tilt: 0, x: 0, y: 0, mouth: 0, anger: 0};
    this.gestureTime=0; this.wasSpeaking=false;
    this.gestureQuaternion=new THREE.Quaternion(); this.gestureEuler=new THREE.Euler();
    this.reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
    this.time = 0; this.last = 0; this.frame = 0; this.visible = true;
    this.makeLights(); this.makeMaterials(); this.makeBody(); this.makeHead(); this.makeHalo(); this.makeGlowPass();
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
    key.shadow.mapSize.set(2048, 2048);
    Object.assign(key.shadow.camera, {left: -4, right: 4, top: 6, bottom: -4, near: .5, far: 20});
    key.shadow.normalBias = .045; key.shadow.bias = -.00015; this.scene.add(key);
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
    this.silver = this.material({color: 0xb8bfd8, metalness: .68, roughness: .27, clearcoat: .7});
    this.edge = this.material({color: 0x34476c, metalness: .8, roughness: .32});
    this.darkMetal = this.material({color: 0x111a2b, metalness: .75, roughness: .3});
    this.fabric = this.material({color: 0x141b29, metalness: .02, roughness: .84, sheen: .45, sheenColor: 0x364760, sheenRoughness: .65, side:THREE.DoubleSide});
    this.fold = this.material({color: 0x202b3d, metalness: .03, roughness: .8, sheen: .3, sheenColor:0x33445b, side:THREE.DoubleSide});
    this.stitch = this.material({color:0x354157,roughness:.9});
    this.glove = this.material({color:0x1b2434,roughness:.78,metalness:.06});
    this.armArmor = this.material({color:0x283449,roughness:.5,metalness:.4});
    this.black = this.material({color: 0x02050a, metalness: .25, roughness: .4});
    this.glass = this.material({color: 0x050914, metalness: .4, roughness: .22, clearcoat: 1, clearcoatRoughness: .15, envMapIntensity: 1.4});
    this.blue = this.material({color: 0x001633, emissive: 0x007cff, emissiveIntensity: .9, metalness: .1, roughness: .65, toneMapped: false});
    this.eyeMaterial = new THREE.MeshBasicMaterial({color:0x00aaff,toneMapped:false});
    this.materials.add(this.eyeMaterial);
    this.mouthMaterial = new THREE.MeshBasicMaterial({color:0x008fd0,toneMapped:false});
    this.materials.add(this.mouthMaterial);
    this.haloMaterial = new THREE.MeshBasicMaterial({color: 0x005be8,toneMapped:false}); this.materials.add(this.haloMaterial);
  }
  makeBody() {
    // Smooth tailoring and compression folds, rather than flat plates on a cylinder.
    const profile = new THREE.CatmullRomCurve3([[1.15,-2.7,0],[1.25,-2.5,0],[1.15,-1.9,0],[1.21,-1.1,0],[1.31,-.35,0],[1.34,.1,0],[1.04,.51,0],[.61,.66,0]].map(vec));
    const g = new THREE.LatheGeometry(profile.getPoints(60).map(p=>new THREE.Vector2(p.x,p.y)),64);
    const positions = g.attributes.position;
    for(let i=0;i<positions.count;i++) {
      const x=positions.getX(i), y=positions.getY(i), z=positions.getZ(i), a=Math.atan2(x,z);
      const waist=Math.exp(-Math.pow((y+1.95)/.6,2));
      const fold=1+.028*Math.sin(a*7+y*4)*waist+.014*Math.sin(a*11-y*9)*Math.exp(-Math.pow((y+.8)/.5,2));
      positions.setXYZ(i,x*fold,y,z*.53*fold-.13);
    }
    g.computeVertexNormals(); this.mesh(g,this.fabric);
    this.tube([[.08,-.46,.57],[.1,-1.3,.53],[.13,-2.1,.51],[.14,-2.64,.52]],.013,this.blue);
    this.tube([[-.06,-.46,.57],[-.04,-1.3,.53],[-.01,-2.1,.51],[0,-2.64,.52]],.035,this.black);
    const teethGeometry = new THREE.BoxGeometry(.035,.025,.022);
    this.geometries.add(teethGeometry);
    const teeth = new THREE.InstancedMesh(teethGeometry,this.edge,56), matrix = new THREE.Matrix4();
    for(let i=0;i<56;i++) {
      const t=Math.floor(i/2)/27;
      matrix.makeTranslation(-.065+t*.06+(i%2)*.055,-.55-t*2.04,.581-t*.045);
      teeth.setMatrixAt(i,matrix);
    }
    this.model.add(teeth);
    const pull = this.box(.09,.16,.035,.025,this.darkMetal); pull.position.set(-.01,-.54,.62);
    for(const side of [-1,1]) {
      this.makePocket(side);
      this.tube([[side*1.13,-.5,.28],[side*1.07,-1.3,.22],[side*1.07,-2.2,.22],[side*1.09,-2.58,.25]],.012,this.stitch);
    }
    for(const y of [-2.54,-2.59,-2.64]) {
      const hem = Array.from({length:33},(_,i)=>{const a=-Math.PI/2+i/32*Math.PI; return [Math.sin(a)*1.19,y,Math.cos(a)*.635-.13];});
      this.tube(hem,.012,this.fold);
    }
    this.makeHood();
    for(const side of [-1,1]) this.makeCollar(side);
    const neck = this.mesh(new THREE.CylinderGeometry(.31,.38,.6,24),this.darkMetal); neck.position.set(0,.96,-.07);
    const badge = this.mesh(new THREE.TorusGeometry(.13,.018,10,32),this.blue); badge.position.set(.88,-.22,.67);
    const badgeCore = this.mesh(new THREE.CylinderGeometry(.045,.045,.025,6),this.eyeMaterial); badgeCore.rotation.x = Math.PI/2; badgeCore.position.set(.88,-.22,.68);
    this.backArm = this.makeArm([-1.38,.27,-.03],[-1.72,-1.14,.46],[.96,-.53,.82],-1);
    this.frontArm = this.makeArm([1.38,.27,-.03],[1.7,-1.32,.65],[-.95,-.7,1.08],1);
  }
  surface(rows,columns,point,material,parent=this.model) {
    const vertices=[],indices=[];
    for(let y=0;y<=rows;y++) for(let x=0;x<=columns;x++) {
      vertices.push(...point(x/columns,y/rows));
      if(y<rows && x<columns) {
        const a=y*(columns+1)+x,b=a+columns+1;
        indices.push(a,a+1,b,a+1,b+1,b);
      }
    }
    const g=new THREE.BufferGeometry(); g.setAttribute('position',new THREE.Float32BufferAttribute(vertices,3));
    g.setIndex(indices); g.computeVertexNormals(); return this.mesh(g,material,parent);
  }
  makeCollar(side) {
    const point=(u,t)=>{
      const inner=.52-.34*t, outer=1.16-.58*t;
      return [side*(inner+(outer-inner)*u),.65-1.25*t,
        .43+.16*Math.sin(t*Math.PI)+.14*t+.16*Math.sin(u*Math.PI)-.12*u];
    };
    this.surface(22,12,point,this.fabric);
    this.tube(Array.from({length:25},(_,i)=>point(0,i/24)),.022,this.fold);
    this.tube(Array.from({length:25},(_,i)=>point(.08,i/24).map((v,j)=>j===2?v+.015:v)),.009,this.stitch);
    this.tube(Array.from({length:25},(_,i)=>point(1,i/24)),.015,this.fold);
    // Short drawcords, with a metal eyelet and tip, sit on the cloth.
    const eyelet=this.mesh(new THREE.TorusGeometry(.038,.009,8,16),this.edge);
    eyelet.position.set(side*.68,.24,.69);
    this.tube([[side*.68,.24,.7],[side*.66,.02,.72],[side*.72,-.28,.73]],.018,this.black);
    const tip=this.mesh(new THREE.CapsuleGeometry(.022,.09,4,8),this.edge); tip.position.set(side*.72,-.31,.73);
  }
  makePocket(side) {
    const point=(u,t)=>{
      const x=.35+u*.62;
      return [side*x,-1.8-t*.54+u*.16,
        Math.sqrt(Math.max(0,1-(x/1.2)**2))*.64-.07+.055*Math.sin(u*Math.PI)*Math.sin(t*Math.PI)];
    };
    this.surface(14,14,point,this.fold);
    const opening=Array.from({length:17},(_,i)=>point(i/16,.04).map((v,j)=>j===2?v+.018:v));
    this.tube(opening,.025,this.black);
    this.tube(Array.from({length:17},(_,i)=>point(i/16,.12).map((v,j)=>j===2?v+.012:v)),.008,this.stitch);
  }
  makeHood() {
    const positions = [], indices = [], lip = [];
    for(let i=0;i<=48;i++) {
      const angle = -.13*Math.PI+i/48*1.26*Math.PI;
      const x = Math.cos(angle), z = -Math.sin(angle);
      const top = [x*1.4,.83+Math.sin(angle)*.2,z*.85-.12];
      lip.push(top);
      positions.push(x*.79,.24,z*.5-.13,...top,x*1.26,.78+Math.sin(angle)*.2,z*.73-.12,x*.7,.27,z*.42-.13);
      if(i<48) for(let j=0;j<3;j++) {
        const a=i*4+j,b=a+4; indices.push(a,b,a+1,b,b+1,a+1);
      }
    }
    const g = new THREE.BufferGeometry(); g.setAttribute('position',new THREE.Float32BufferAttribute(positions,3)); g.setIndex(indices); g.computeVertexNormals();
    const material = this.material({color:0x121b2d,roughness:.66,metalness:.15,side:THREE.DoubleSide});
    this.mesh(g,material); this.tube(lip,.022,this.blue);
  }
  makeArm(shoulder, elbow, wrist, side) {
    const arm=new THREE.Group(); arm.position.copy(vec(shoulder)); this.model.add(arm);
    const b=vec(elbow).sub(vec(shoulder)), c=vec(wrist).sub(vec(shoulder));
    const direction=c.clone().sub(b).normalize();
    const end=c.clone().addScaledVector(direction,-.22);
    const curve=new THREE.CatmullRomCurve3([new THREE.Vector3(0,.08,0), b.clone().multiplyScalar(.48), b,
      b.clone().lerp(end,.52),end]);
    const frames=curve.computeFrenetFrames(72,false);
    const sleeveMesh=this.surface(72,32,(u,t)=>{
      const index=Math.round(t*72), angle=u*Math.PI*2, center=curve.getPointAt(t);
      const radius=.44-.16*Math.pow(t,2)+.05*Math.exp(-Math.pow((t-.43)/.18,2));
      const elbowFold=Math.exp(-Math.pow((t-.47)/.18,2));
      const wrinkle=1+.06*Math.sin(t*65+Math.sin(angle)*2)*elbowFold+.025*Math.sin(angle*6+t*22);
      const normal=frames.normals[index].clone().multiplyScalar(Math.cos(angle));
      normal.addScaledVector(frames.binormals[index],Math.sin(angle));
      return center.addScaledVector(normal,radius*wrinkle).toArray();
    },this.fabric,arm);
    // Two weighted bones bend the continuous sleeve at the elbow. Accessories
    // follow the forearm bone, while the shoulder remains attached to the torso.
    let elbowRow=0, nearest=Infinity;
    for(let i=0;i<=72;i++) {
      const distance=curve.getPointAt(i/72).distanceToSquared(b);
      if(distance<nearest){nearest=distance;elbowRow=i;}
    }
    const skinIndices=[],skinWeights=[];
    for(let row=0;row<=72;row++) for(let column=0;column<=32;column++) {
      const blend=THREE.MathUtils.smoothstep(row,elbowRow-5,elbowRow+5);
      skinIndices.push(0,1,0,0);skinWeights.push(1-blend,blend,0,0);
    }
    sleeveMesh.geometry.setAttribute('skinIndex',new THREE.Uint16BufferAttribute(skinIndices,4));
    sleeveMesh.geometry.setAttribute('skinWeight',new THREE.Float32BufferAttribute(skinWeights,4));
    const sleeve=new THREE.SkinnedMesh(sleeveMesh.geometry,this.fabric);
    sleeve.castShadow=true;sleeve.receiveShadow=true;sleeve.frustumCulled=false;
    arm.remove(sleeveMesh);arm.add(sleeve);
    const shoulderBone=new THREE.Bone(),elbowBone=new THREE.Bone();
    elbowBone.position.copy(b);shoulderBone.add(elbowBone);sleeve.add(shoulderBone);
    arm.updateMatrixWorld(true);
    const skeleton=new THREE.Skeleton([shoulderBone,elbowBone]);sleeve.bind(skeleton);this.skeletons.push(skeleton);
    const forearm=new THREE.Group();forearm.position.copy(b).negate();elbowBone.add(forearm);
    const cap=this.mesh(new THREE.SphereGeometry(.46,24,16),this.fold,arm);
    cap.scale.set(1,1.04,.95);
    const plate=this.box(.58,.46,.06,.14,this.darkMetal,arm);
    plate.position.set(side*.06,.04,.38); plate.rotation.z=side*.2;
    this.tube([[side*.25,.2,.42],[side*.34,.04,.46],[side*.29,-.14,.43]],.018,this.blue,arm);
    // Forearm hardware follows the sleeve's curvature and has tapered, closed edges.
    const normal=new THREE.Vector3(0,0,1).addScaledVector(direction,-direction.z).normalize();
    const across=new THREE.Vector3().crossVectors(direction,normal).normalize();
    const orientation=new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(across,direction,normal));
    const bracer=new THREE.Group(); bracer.position.copy(b).addScaledVector(direction,side<0?.35:.65);
    bracer.quaternion.copy(orientation); forearm.add(bracer);
    const platePoint=(u,t,offset=0)=>{
      const w=.32*(.78+.22*Math.sin(Math.PI*t)), x=(u*2-1)*w;
      return [x,(t-.5)*.78,Math.sqrt(.48**2-x*x)+offset];
    };
    this.surface(16,14,(u,t)=>platePoint(u,t,.018),side<0?this.silver:this.armArmor,bracer);
    for(const edge of [0,1]) this.tube(Array.from({length:17},(_,i)=>platePoint(edge,i/16,.018)),.016,this.edge,bracer);
    for(const endT of [0,1]) this.tube(Array.from({length:17},(_,i)=>platePoint(i/16,endT,.018)),.016,this.edge,bracer);
    this.tube(Array.from({length:17},(_,i)=>platePoint(.07,i/16,.045)),.011,this.blue,bracer);
    const cuff=new THREE.Group(); cuff.position.copy(c).addScaledVector(direction,-.22); cuff.quaternion.copy(orientation); forearm.add(cuff);
    const knit=this.mesh(new THREE.CylinderGeometry(.265,.3,.22,32),this.glove,cuff);
    for(const y of [-.07,0,.07]) {
      const rib=this.mesh(new THREE.TorusGeometry(.28-y*.12,.012,6,32),this.fold,cuff); rib.rotation.x=Math.PI/2; rib.position.y=y;
    }
    const hand=this.makeHand(c,orientation,side,forearm);
    arm.userData.rig={elbow:elbowBone,hand,restHand:orientation.clone(),shoulderY:arm.position.y,side,sleeve};
    return arm;
  }
  makeHand(position,orientation,side,parent) {
    const hand=new THREE.Group(); hand.position.copy(position); hand.quaternion.copy(orientation); parent.add(hand);
    hand.name=side<0?'sam-hand-back':'sam-hand-front';
    hand.userData.fingers=[];
    const palm=this.mesh(new THREE.SphereGeometry(1,24,16),this.glove,hand);
    palm.scale.set(.235,.265,.12); palm.position.y=.035;
    const back=this.box(.29,.24,.018,.075,this.fold,hand); back.position.set(0,.07,.11);
    // Fingers rest along the opposite sleeve, with a gentle bend at each joint.
    // They do not loop back into a clenched fist or leave a hollow grip.
    for(let i=0;i<4;i++) {
      const x=(i-1.5)*.108, length=[.28,.34,.32,.25][i], root=.22-Math.abs(i-1.5)*.025;
      const finger=new THREE.Group();finger.position.set(x,root,0);hand.add(finger);hand.userData.fingers.push(finger);
      this.tube([[0,0,.035],[0,length*.42,.025],[-x*.03,length*.78,-.035],[-x*.08,length,-.11]],.046,this.glove,finger);
      const knuckle=this.mesh(new THREE.SphereGeometry(.049,12,8),this.glove,finger);
      knuckle.position.set(0,.02,.06); knuckle.scale.set(1,.9,.48);
      this.tube([[-.029,length*.48,.066],[0,length*.5,.067],[.029,length*.48,.066]],.005,this.stitch,finger);
    }
    const thumb=new THREE.Group();thumb.position.set(side*.18,-.04,.015);hand.add(thumb);hand.userData.thumb=thumb;
    this.tube([[0,0,0],[side*.09,.14,.02],[side*.1,.27,-.04],[side*.05,.34,-.115]],.058,this.glove,thumb);
    for(const x of [-.09,0,.09]) this.tube([[x,-.035,.134],[x,.07,.145],[x,.15,.137]],.006,this.stitch,hand);
    return hand;
  }
  makeHead() {
    this.headPivot = new THREE.Group(); this.headPivot.position.set(0,.98,-.05); this.model.add(this.headPivot);
    const head = new THREE.Group(); head.position.y = .99; head.scale.setScalar(.89); head.rotation.set(0,-.12,.13); this.headPivot.add(head);
    const silhouette = helmetOutline();
    const shell = this.extrude(silhouette,.9,.055,this.darkMetal,head); shell.scale.set(1.65,1.08,1); shell.position.z = -.12;
    this.makeHelmetFrame(head);
    this.makeVisor(head);
    const outline = silhouette.getSpacedPoints(96).map(p=>[p.x*1.73,p.y*1.16,.16]);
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
    // Keep every luminous face element clear of the most convex part of the glass.
    // Bloom comes from the render pass, so no overlapping glow planes are needed.
    this.faceDepth=.67;
    this.gaze = new THREE.Group(); head.add(this.gaze); this.eyes = [];
    for(const side of [-1,1]) {
      const eye = new THREE.Group(); eye.position.set(side*.72,-.22,this.faceDepth); eye.scale.x = -side; this.gaze.add(eye); this.eyes.push(eye);
      const shape = new THREE.Shape(); shape.moveTo(-.55,.18); shape.lineTo(.49,-.06); shape.quadraticCurveTo(-.3,-.37,-.55,.18);
      const light=this.extrude(shape,.008,.003,this.eyeMaterial,eye);
      light.castShadow=false; light.receiveShadow=false;
    }
    this.makeMouth(head);
  }
  makeMouth(parent) {
    const geometry=new THREE.BufferGeometry(), indices=[];
    geometry.setAttribute('position',new THREE.Float32BufferAttribute(new Float32Array(49*2*3),3).setUsage(THREE.DynamicDrawUsage));
    for(let i=0;i<48;i++) {const a=i*2; indices.push(a,a+2,a+1,a+1,a+2,a+3);}
    geometry.setIndex(indices);
    this.mouth=this.mesh(geometry,this.mouthMaterial,parent); this.mouth.name='sam-mouth';
    this.mouth.position.set(0,-.62,this.faceDepth); this.mouth.castShadow=false; this.mouth.receiveShadow=false; this.mouth.frustumCulled=false;
    this.updateMouth(0);
  }
  updateMouth(open) {
    const positions=this.mouth.geometry.attributes.position;
    for(let i=0;i<=48;i++) {
      const a=i/48*Math.PI*2, c=Math.cos(a), s=Math.sin(a);
      for(let edge=0;edge<2;edge++) {
        const stroke=edge===0?.009:-.009;
        const x=Math.sign(c)*Math.pow(Math.abs(c),1-open*.35);
        const y=Math.sign(s)*Math.pow(Math.abs(s),1-open*.25);
        positions.setXYZ(i*2+edge,x*(.31+open*.035+stroke),
          y*(.009+open*.085+stroke)-.022*(1-c*c)*(1-open),0);
      }
    }
    positions.needsUpdate=true;
  }
  makeHelmetFrame(parent) {
    const points = helmetOutline().getSpacedPoints(96);
    // A tapered rim has several distinct surface angles instead of a flat front plate.
    const rings = [[1.65,1.08,-.4],[1.76,1.18,.06],[1.73,1.15,.29],[1.57,1.00,.66],[1.49,.92,.63],[1.45,.89,.51]];
    for(let band=0;band<rings.length-1;band++) {
      const positions = [], indices = [];
      for(let i=0;i<points.length;i++) {
        const p=points[i];
        for(const [x,y,z] of [rings[band],rings[band+1]]) positions.push(p.x*x,p.y*y,z);
        if(i<points.length-1) { const a=i*2; indices.push(a,a+2,a+1,a+1,a+2,a+3); }
      }
      const g = new THREE.BufferGeometry(); g.setAttribute('position',new THREE.Float32BufferAttribute(positions,3)); g.setIndex(indices); g.computeVertexNormals();
      this.mesh(g,band===0 ? this.edge : band===4 ? this.black : this.silver,parent);
    }
  }
  makeVisor(parent) {
    const points = helmetOutline().getSpacedPoints(96), positions = [], indices = [];
    for(let ring=0;ring<=8;ring++) {
      const radius=ring/8;
      points.forEach((p,i) => {
        positions.push(p.x*1.45*radius,p.y*.89*radius,.51+.08*(1-radius*radius));
        if(ring<8 && i<points.length-1) {
          const a=ring*points.length+i,b=a+points.length;
          indices.push(a,b,b+1,a,b+1,a+1);
        }
      });
    }
    const g = new THREE.BufferGeometry(); g.setAttribute('position',new THREE.Float32BufferAttribute(positions,3)); g.setIndex(indices); g.computeVertexNormals();
    this.visor=this.mesh(g,this.glass,parent);
    this.visor.name='sam-visor';
    this.visor.receiveShadow=false;
  }
  makeHalo() {
    const halo = this.mesh(new THREE.TorusGeometry(2.14,.014,8,128,Math.PI*1.85),this.haloMaterial);
    halo.position.set(0,1.75,-1.05); halo.rotation.set(0,-.1,-.85); halo.castShadow = false;
  }
  makeGlowPass() {
    // A small separable bloom pass gives emissive geometry a soft optical glow.
    // Its input is the live 3D render; it never loads or substitutes an illustration.
    this.sceneTarget = new THREE.WebGLRenderTarget(1,1,{type:THREE.HalfFloatType,samples:4});
    this.glowTarget = new THREE.WebGLRenderTarget(1,1,{type:THREE.HalfFloatType,depthBuffer:false});
    const vertexShader = 'varying vec2 vUv; void main(){vUv=uv; gl_Position=vec4(position.xy,0.,1.);}';
    this.blurMaterial = new THREE.ShaderMaterial({depthTest:false,depthWrite:false,
      uniforms:{source:{value:this.sceneTarget.texture},stepSize:{value:new THREE.Vector2()}},vertexShader,
      fragmentShader:`varying vec2 vUv; uniform sampler2D source; uniform vec2 stepSize;
        vec3 bright(vec2 uv){vec3 c=texture2D(source,uv).rgb;
          float blue=max(c.b-max(c.r,c.g)*.85,0.); float red=max(c.r-max(c.b,c.g)*.85,0.);
          return min(c,vec3(2.))*smoothstep(.18,.85,max(c.r,c.b))*clamp(blue+red,0.,1.);}
        void main(){vec3 c=bright(vUv)*.227027;
          c+=(bright(vUv+stepSize*1.384615)+bright(vUv-stepSize*1.384615))*.316216;
          c+=(bright(vUv+stepSize*3.230769)+bright(vUv-stepSize*3.230769))*.070270;
          gl_FragColor=vec4(c,1.);}`});
    this.compositeMaterial = new THREE.ShaderMaterial({depthTest:false,depthWrite:false,
      uniforms:{source:{value:this.sceneTarget.texture},glow:{value:this.glowTarget.texture},stepSize:{value:new THREE.Vector2()}},vertexShader,
      fragmentShader:`varying vec2 vUv; uniform sampler2D source; uniform sampler2D glow; uniform vec2 stepSize;
        void main(){vec4 base=texture2D(source,vUv); vec3 b=texture2D(glow,vUv).rgb*.227027;
          b+=(texture2D(glow,vUv+stepSize*1.384615).rgb+texture2D(glow,vUv-stepSize*1.384615).rgb)*.316216;
          b+=(texture2D(glow,vUv+stepSize*3.230769).rgb+texture2D(glow,vUv-stepSize*3.230769).rgb)*.070270;
          gl_FragColor=vec4(base.rgb+b*.7,clamp(base.a+max(b.r,max(b.g,b.b))*.7,0.,1.));
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }`});
    this.materials.add(this.blurMaterial); this.materials.add(this.compositeMaterial);
    this.postScene = new THREE.Scene(); this.postCamera = new THREE.Camera();
    this.screenQuad = this.mesh(new THREE.PlaneGeometry(2,2),this.blurMaterial,this.postScene);
    this.screenQuad.frustumCulled = false; this.screenQuad.castShadow = false;
  }
  render() {
    this.renderer.info.reset();
    this.renderer.setRenderTarget(this.sceneTarget); this.renderer.render(this.scene,this.camera);
    this.screenQuad.material = this.blurMaterial;
    this.renderer.setRenderTarget(this.glowTarget); this.renderer.render(this.postScene,this.postCamera);
    this.screenQuad.material = this.compositeMaterial;
    this.renderer.setRenderTarget(null); this.renderer.render(this.postScene,this.postCamera);
  }
  resize() {
    const {width,height} = this.host.getBoundingClientRect();
    if(!width || !height) { this.pause(); return; }
    this.renderer.setSize(width,height,false); this.camera.aspect = width/height; this.camera.updateProjectionMatrix();
    const pixelRatio=this.renderer.getPixelRatio(), w=Math.round(width*pixelRatio), h=Math.round(height*pixelRatio);
    this.sceneTarget.setSize(w,h); this.glowTarget.setSize(Math.max(1,Math.round(w/2)),Math.max(1,Math.round(h/2)));
    this.blurMaterial.uniforms.stepSize.value.set(2/w,0); this.compositeMaterial.uniforms.stepSize.value.set(0,4/h);
    this.resume();
  }
  updateGestures(dt,t,reduced) {
    const m=this.motion,speaking=this.host.dataset.phase==='speaking';
    if(speaking&&!this.wasSpeaking)this.gestureTime=0;
    this.wasSpeaking=speaking;
    if(speaking&&!reduced)this.gestureTime+=dt;
    const pose=Math.floor(this.gestureTime/3.4)%3;
    // Present a point, open both palms, then hand the explanation to the other arm.
    const explanation=[[1,0],[1,1],[0,1]][pose];
    const anger=reduced?0:m.anger,activity=reduced?0:m.speaking;
    const beat=Math.sin(t*(2.2+anger*1.8))*m.audio*activity;
    const blend=reduced?1:1-Math.exp(-dt*(3.4+anger*.9));
    [this.frontArm,this.backArm].forEach((arm,index)=>{
      const rig=arm.userData.rig,side=rig.side;
      const explain=explanation[index]*activity*(1-anger);
      const tense=anger*(.7+.3*activity);
      const emphasis=beat*(anger?.055:.025);
      this.gestureEuler.set(-.14*explain-.04*tense,-side*.035*explain,side*(.13*explain+.035*tense));
      this.gestureQuaternion.setFromEuler(this.gestureEuler);arm.quaternion.slerp(this.gestureQuaternion,blend);
      arm.position.y=damp(arm.position.y,rig.shoulderY+.065*tense,reduced?1000:4,dt);
      this.gestureEuler.set(-.12*explain+emphasis,side*(1.38*explain+.76*tense),-side*(.25*explain+.43*tense+emphasis));
      this.gestureQuaternion.setFromEuler(this.gestureEuler);rig.elbow.quaternion.slerp(this.gestureQuaternion,blend);
      this.gestureEuler.set(.2*explain-.12*tense,side*(2.25*explain+.2*tense),side*.07*explain);
      this.gestureQuaternion.setFromEuler(this.gestureEuler).premultiply(rig.restHand);
      rig.hand.quaternion.slerp(this.gestureQuaternion,blend);
      rig.hand.userData.fingers.forEach((finger,i)=>{
        finger.rotation.x=damp(finger.rotation.x,.12*explain-.98*tense,reduced?1000:7,dt);
        finger.rotation.z=damp(finger.rotation.z,(i-1.5)*.05*explain,reduced?1000:7,dt);
      });
      rig.hand.userData.thumb.rotation.x=damp(rig.hand.userData.thumb.rotation.x,-.55*tense,reduced?1000:7,dt);
      rig.hand.userData.thumb.rotation.z=damp(rig.hand.userData.thumb.rotation.z,-side*.22*explain+side*.18*tense,reduced?1000:7,dt);
    });
    this.model.rotation.x=reduced?0:.095*anger+.012*activity*Math.sin(t*1.3);
    this.model.rotation.y=reduced?0:.02*activity*Math.sin(t*.8);
    this.model.position.z=.1*anger;
  }
  animate = now => {
    this.frame = 0;
    if (!this.host.isConnected || document.hidden || !this.visible) return;
    const dt = Math.min((now-(this.last || now))/1000,.05); this.last = now; this.time += dt;
    const t = this.time, m = this.motion, phase = this.host.dataset.phase, reduced = this.reducedMotion.matches;
    m.speaking = damp(m.speaking,phase === 'speaking' ? 1 : 0,3,dt);
    m.anger=damp(m.anger,this.host.dataset.tone==='angry'?1:0,3,dt);
    m.audio = damp(m.audio,this.host.speechLevel || 0,7,dt);
    const mouthTarget=reduced || phase!=='speaking' ? 0 : this.host.hasSpeechLevel
      ? Math.min(1,(this.host.speechLevel || 0)*1.5) : .25+.18*Math.sin(t*9);
    m.mouth=damp(m.mouth,mouthTarget,mouthTarget>m.mouth?20:12,dt);
    this.updateMouth(reduced?0:m.mouth);
    m.listen = damp(m.listen,this.host.listenLevel || 0,5,dt);
    m.tilt = damp(m.tilt,['listening','hearing'].includes(phase) ? -.07 : phase === 'thinking' ? .05 : 0,3,dt);
    m.x = damp(m.x,this.host.lookX || 0,3,dt); m.y = damp(m.y,this.host.lookY || 0,3,dt);
    const active = reduced ? 0 : m.speaking*(.25 + m.audio*.75);
    this.model.position.y = reduced ? 0 : Math.sin(t*(1.25+m.anger*.8))*(.012+m.anger*.006);
    this.headPivot.rotation.set(reduced ? 0 : Math.sin(t*(2.4+m.anger))* .025*active+m.y*.015+.07*m.anger,
      reduced ? 0 : Math.sin(t*1.45)*.08*active+m.x*.035,
      reduced ? 0 : Math.sin(t*1.8)*.025*active+m.tilt);
    this.updateGestures(dt,t,reduced);
    this.gaze.position.set(reduced ? 0 : m.x*.035+Math.sin(t*.7)*.01, reduced ? 0 : -m.y*.025,0);
    const blinkTime = t % 6.4, blink = !reduced && blinkTime>5.9 && blinkTime<6.16 ? 1-.92*Math.sin((blinkTime-5.9)/.26*Math.PI) : 1;
    this.eyes.forEach((eye,i)=>{eye.scale.y=blink*(1-.2*m.anger);eye.rotation.z=(i===0?-1:1)*.075*m.anger;});
    const angry = this.host.dataset.tone === 'angry';
    this.eyeMaterial.color.setHex(angry ? 0xff493d : 0x00aaff);
    this.mouthMaterial.color.setHex(angry ? 0xd93226 : 0x008fd0);
    this.blue.emissive.setHex(angry ? 0xc61708 : 0x007cff);
    this.haloMaterial.color.setHex(angry ? 0xe83415 : 0x005be8);
    this.render();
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
    this.skeletons.forEach(s=>s.dispose());
    this.environment.dispose(); this.sceneTarget.dispose(); this.glowTarget.dispose();
    this.renderer.dispose(); this.renderer.forceContextLoss();
  }
}
