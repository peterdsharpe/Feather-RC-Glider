@fragment fn fs(v: Out, @builtin(front_facing) front: bool) -> GBuffer { return gbuffer(painted(material(v, front), v), v.rel, v.moved); }
