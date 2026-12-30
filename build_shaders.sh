#!/bin/sh
# Rebuilds shaders/*.spv, all at the same time. Needs glslangValidator (package glslang-tools, or the Vulkan SDK on Windows).
cd "$(dirname "$0")/shaders" || exit 1
jobs=""; g() { glslangValidator --quiet --target-env vulkan1.3 "$@" & jobs="$jobs $!"; }
for s in cull.comp scan.comp emit.comp box.vert vis.frag resolve.comp; do g "$s" -o "$s.spv"; done
cd street || exit 1
for s in inst_cull.comp scan.comp inst_emit.comp lod.comp cl_cull.comp cl_emit.comp cluster.mesh occluder.mesh hzb.comp opaque.frag masked.frag ao.comp need.comp shade.comp lidar.comp voxel.comp probe.comp expose.comp glow.comp optics.comp jpeg.comp bounce.comp calm.comp; do g "$s" -o "$s.spv"; done
g -DDEPTH_PASS masked.frag -o masked_depth.frag.spv
g -DLENS need.comp -o need_lens.comp.spv
for v in RAYS LENS METER; do g -D$v shade.comp -o shade_$(echo $v | tr A-Z a-z).comp.spv; done
g -DRAYS -DLENS shade.comp -o shade_rays_lens.comp.spv
g -DRAYS -DMETER shade.comp -o shade_rays_meter.comp.spv
g -DLENS -DMETER shade.comp -o shade_lens_meter.comp.spv
g -DRAYS -DLENS -DMETER shade.comp -o shade_rays_lens_meter.comp.spv
g -DTRACED ao.comp -o ao_rays.comp.spv
g -DPHOTO shade.comp -o shade_photo.comp.spv
g -DPHOTO -DLENS shade.comp -o shade_photo_lens.comp.spv
bad=0; for j in $jobs; do wait "$j" || bad=1; done; exit $bad
