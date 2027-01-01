# Sources of what the simulator loads

**World.** Heights, aerial pictures, roads, waters, land cover and the houses' roofs: swissALTI3D, swissALTIRegio, swissSURFACE3D Raster, SWISSIMAGE, swissTLM3D and swissBUILDINGS3D 3.0, © swisstopo (open government data, free use with the source named). The materials near by: Poly Haven (CC0): leafy_grass, grass_path_2, ganges_river_pebbles, rock_face_03, rocks_ground_01, asphalt_04, forest_ground_04, snow_02, marble_cliff_05, weathered_brown_planks, wood_planks_grey, roof_slates_03, roof_slates_02, white_stucco_02. The pilot: MakeHuman's base mesh, bones, shirt, shoes, hair and skin (CC0; makehumancommunity.org), posed by us. Walls, windows, the church, the boulders' shapes, and the pilot's hat and things: our own.

**Air.** `air-wind`: our own solution of the flow over swissALTI3D's terrain, with forest from swissSURFACE3D Raster, both © swisstopo (open government data, free use with the source named).

**Sky.** Stars: Yale Bright Star Catalogue, 5th edition (Hoffleit and Warren 1991, public domain). The moon: NASA's CGI Moon Kit (SVS 4720, Lunar Reconnaissance Orbiter; public domain). The Milky Way: NASA/Goddard Space Flight Center Scientific Visualization Studio, Deep Star Maps 2020 (SVS 4851), from Gaia DR2 (ESA/Gaia/DPAC). Spectra of the sun and of ozone behind the air's colors: as tabulated in E. Bruneton's precomputed_atmospheric_scattering (BSD). Clouds, mist and air: our own.

**Plants.** Where the trees stand, their heights, crowns and kinds: from swissSURFACE3D Raster, swissALTI3D and SWISSIMAGE, © swisstopo (open government data, free use with the source named). The trees, grasses and flowers themselves: grown by our own rules (`render/src/trees_grow.rs`, `grass_heads.rs`), no models or pictures of others.
