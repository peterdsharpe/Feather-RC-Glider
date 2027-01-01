@fragment fn fs(v: Out, @builtin(front_facing) front: bool) -> GBuffer { return gbuffer(material(v, front), v.rel, v.moved); }
