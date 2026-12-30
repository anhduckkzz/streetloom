"""python tools/car_models.py MODELS OUT [name ...]   ->  OUT/<name>.npz, one untextured mesh in the materials of tools/cars.py; tools/car_levels.py makes the levels from it.
MODELS is a folder with the GLB files named in CARS (https://mint.gg/free-3d-models, CC0 1.0). Needs numpy, scipy and opencv. x forward, y left, z up, metres.

Each model is one closed mesh with one blurred texture. Only its shape is kept: from the colours and the place on the car this works out what is paint, window, lamp and grille,
cuts the triangles along the borders, takes the better (left) half twice, and leaves the wheels out, which cars.py puts in."""
import json, struct, sys
from multiprocessing import Pool
import cv2, numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import map_coordinates
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
SIZE = 1024
# reach: how far back the outlines of the nose go, clad: width of the plastic round the wheels, sill and bumper: height of the plastic between the wheels and at the front, sunroof: half width, x from and to, well: outer side of the wheel wells, drop: cut off below this near the wheels
# size: length, width with mirrors, height; belt: lower edge of the windows, roof: their upper limit; wheel: x of the axles, radius, outer side; lamp: |y| and z of the front lamps,
# rear: x from and to, half width at the top and bottom of a rear window the texture does not have; close: gaps narrower than twice this between side windows are filled, nose: the same for the grille;
# spot: middle and radius of what shines in them; skirt: height up to which the rear bumper is black; doors: x of the front gap at the sill and at the belt, of the post, and of the rear gap;
# tail: |y| from, z from and to, x below; plate: height at the front and the rear
CARS = dict(
    sedan=dict(skirt=0.36, doors=(0.95, 0.88, -0.22, -0.8, -1.1), file="orange-sedan-car", size=(4.696, 2.19, 1.47), belt=.97, wheel=(1.44, -1.30, .35, .94), lamp=(.45, .92, .60, .84), spot=[(.66, .73, .042), (.77, .75, .032)], tail=(.50, .77, .92, -1.72), plate=(.33, .79), ring="chrome"),
    coupe=dict(skirt=.24, doors=(.92, .86, -.45), file="white-compact-coupe", size=(4.496, 2.21, 1.40), belt=.92, roof=1.345, wheel=(1.358, -1.38, .385, 1.03), lamp=(.53, .915, .645, .77), spot=[(.66, .70, .030), (.78, .715, .028)], tail=(.55, .83, 1.0, -1.82), plate=(.50, .62)),
    hatch=dict(skirt=0.37, doors=(0.72, 0.66, -0.36, -0.9, -1.08), file="lime-green-hatchback-car", size=(4.046, 2.11, 1.52), belt=.98, wheel=(1.14, -1.36, .325, .92), lamp=(.40, .90, .62, .84), spot=[(.60, .73, .045), (.71, .75, .034)], tail=(.62, .83, 1.01, -1.58), plate=(.44, .72)),
    wagon=dict(lens=(.50, .93, .62, .74), skirt=0.33, doors=(0.95, 0.86, -0.25, -0.92, -1.1), file="shooting-brake-wagon", size=(4.796, 2.19, 1.45), belt=.99, wheel=(1.435, -1.43, .37, 1.02), lamp=(.45, .95, .61, .78), spot=[(.66, .69, .026), (.76, .70, .022)], tail=(.50, .81, .93, -1.88), plate=(.40, .62)),
    mini=dict(close=.015, nose=.012, skirt=0.38, doors=(0.72, 0.66, -0.52), file="blue-city-car", size=(3.646, 2.01, 1.60), belt=1.01, wheel=(1.12, -1.28, .30, .86), lamp=(.36, .75, .58, .90), spot=[(.60, .745, .070)], tail=(.56, .70, .92, -1.42), plate=(.45, .55)),
    taxi=dict(drop=.23, skirt=0.39, doors=(0.92, 0.85, -0.23, -0.85, -1.08), file="yellow-taxi-cab", size=(4.696, 2.19, 1.68), belt=1.02, roof=1.47, wheel=(1.41, -1.355, .365, .97), lamp=(.52, .92, .66, .88), spot=[(.66, .77, .040), (.77, .78, .032)], tail=(.56, .86, 1.02, -1.86), plate=(.52, .68), paint="fixed", badge=(.10, .64, .90)),
    pickup=dict(bumper=.60, clad=.13, sill=.53, cabin=-.95, skirt=.62, doors=(1.24, 1.14, 0.3, -0.66, -0.66), file="electric-pickup-truck", size=(5.396, 2.29, 1.88), belt=1.33, wheel=(1.82, -1.585, .457, 1.11), lens=(-.2, .93, .90, 1.10), lamp=(.58, 1.0, .88, 1.14), spot=[(.72, 1.0, .040), (.83, 1.0, .040)], tail=(.80, .92, 1.27, -2.40), plate=(.60, .60)),
    minibus=dict(close=.12, skirt=0.45, doors=(1.02, 0.96, -0.05, -1.08, -1.08), file="orange-minivan", size=(5.446, 2.35, 2.02), belt=1.24, roof=1.955, wheel=(1.585, -1.65, .43, 1.02), lamp=(.48, .95, .83, 1.10), spot=[(.66, .96, .050), (.79, .98, .038)], tail=(.72, .94, 1.25, -2.15), plate=(.62, .98), badge=(.08, .80, 1.05)),
    crossover=dict(bumper=.445, clad=.07, sill=.42, drop=.285, sunroof=(.43, -.80, .25), skirt=.55, doors=(.95, .90, -.15, -.85, -1.15), file="silver-crossover-suv", size=(4.6, 2.10, 1.72), belt=1.12, roof=1.62, wheel=(1.377, -1.38, .39, .95), lamp=(.48, .84, .85, .985), spot=[(.62, .92, .035), (.72, .93, .035)], tail=(.55, .96, 1.16, -1.80), plate=(.60, .98)),
    esuv=dict(bumper=.41, clad=.001, sill=.38, skirt=.42, doors=(.95, .88, -.15, -.98, -1.25), file="blue-electric-suv", size=(4.7, 2.22, 1.72), belt=1.12, roof=1.65, wheel=(1.417, -1.54, .44, .98), lamp=(.45, .87, .825, .955), spot=[(.62, .87, .028), (.74, .89, .028)], tail=(.62, .95, 1.16, -1.75), plate=(.60, .92)),
    bigsuv=dict(bumper=.53, clad=.07, sill=.45, sunroof=(.43, -.70, .15), skirt=.55, doors=(1.0, .95, -.10, -.87, -1.2), file="white-suv", size=(4.8, 2.25, 1.88), belt=1.24, roof=1.77, wheel=(1.477, -1.393, .483, 1.02), lamp=(.54, .89, 1.0, 1.13), spot=[(.66, 1.06, .028), (.78, 1.06, .028)], tail=(.60, 1.08, 1.25, -1.98), plate=(.62, 1.02)),
    offroad=dict(bumper=.775, clad=.11, sill=.70, well=.98, skirt=.76, doors=(.90, .92, -.25, -.85, -1.0), file="red-suv", size=(4.6, 2.25, 1.98), belt=1.27, roof=1.90, wheel=(1.445, -1.393, .51, 1.09), lamp=(.58, .84, .94, 1.14), spot=[(.73, 1.035, .060)], tail=(.78, .95, 1.22, -1.98), plate=(.58, .72)),
    compact=dict(skirt=.28, doors=(.80, .78, -.28, -.95, -1.22), file="beige-hatchback-car", size=(4.25, 2.02, 1.50), belt=.96, roof=1.43, wheel=(1.265, -1.39, .352, .92), lamp=(.55, .81, .635, .79), spot=[(.66, .71, .032), (.75, .72, .026)], tail=(.58, .86, 1.02, -1.68), plate=(.55, .56)),
    hothatch=dict(skirt=.30, doors=(.78, .72, -.50), file="red-hot-hatchback", size=(4.3, 2.10, 1.48), belt=.90, roof=1.42, wheel=(1.23, -1.415, .335, .96), lamp=(.36, .77, .575, .73), spot=[(.58, .66, .030), (.69, .675, .032)], tail=(.55, .80, .98, -1.80), plate=(.51, .62)),
    fastback=dict(rear=(-1.80, -.80, .46, .55), skirt=.28, doors=(.95, .88, -.12, -.92, -1.1), file="electric-coupe", size=(4.75, 2.20, 1.40), belt=.97, roof=1.33, wheel=(1.435, -1.467, .378, .95), lamp=(.45, .85, .60, .72), spot=[(.62, .655, .022), (.74, .67, .022)], tail=(.50, .78, .93, -2.0), plate=(.45, .62)),
    saloon=dict(skirt=.28, doors=(.98, .92, -.12, -.93, -1.15), file="green-sedan-car", size=(4.9, 2.12, 1.53), belt=.98, roof=1.44, wheel=(1.503, -1.37, .388, .94), lamp=(.49, .85, .665, .84), spot=[(.64, .755, .034), (.75, .765, .034)], tail=(.58, .86, 1.03, -1.98), plate=(.50, .75), ring="chrome"),
    classic=dict(bumper=.63, sill=.30, skirt=.60, doors=(.88, .86, -.27, -.95, -1.13), file="1980s-boxy-sedan", size=(4.7, 2.05, 1.53), belt=.98, roof=1.475, wheel=(1.403, -1.357, .36, .89), lens=(.50, .775, .675, .815), lamp=(.50, .785, .66, .83), spot=[(.635, .745, .056)], tail=(.62, .74, .93, -2.2), plate=(.55, .82)),
    boxy=dict(reach=.32, drop=.45, bumper=.80, sill=.52, skirt=.70, cabin=-1.88, doors=(.86, .88, -.17, -.58, -.86), file="1990s-boxy-suv", size=(4.3, 2.02, 1.80), belt=1.20, roof=1.73, wheel=(1.366, -1.059, .40, .84), lens=(.49, .80, .885, 1.02), lamp=(.48, .81, .87, 1.03), spot=[(.585, .952, .056)], tail=(.66, .84, 1.04, -1.70), plate=(.58, .60)),
    mpv=dict(skirt=.30, doors=(.97, .92, -.03, -.92, -1.0), file="yellow-minivan", size=(4.8, 2.25, 1.80), belt=1.06, roof=1.68, wheel=(1.414, -1.443, .376, .96), lamp=(.50, .89, .74, .94), spot=[(.66, .83, .045), (.79, .84, .036)], tail=(.64, .79, 1.09, -2.05), plate=(.58, .90), badge=(.10, .70, .86)),
    panel=dict(bumper=.835, sill=.34, skirt=.62, doors=(.92, .95, -.45), file="compact-cargo-van", size=(4.4, 2.32, 2.02), belt=1.20, roof=1.90, wheel=(1.35, -1.482, .408, .94), lamp=(.53, .86, .855, 1.125), spot=[(.66, .99, .055), (.77, .98, .040)], tail=(.69, .93, 1.32, -1.93), plate=(.62, .88), badge=(.10, .84, 1.02)),
    kei=dict(bumper=.73, sill=.28, skirt=.69, doors=(.66, .97, -.05, -.74, -.76), file="compact-boxy-minivan", size=(3.3, 1.95, 2.05), belt=1.29, roof=1.90, wheel=(1.065, -1.152, .33, .82), lamp=(.47, .78, .81, 1.045), spot=[(.60, .935, .078)], tail=(.66, .84, 1.10, -1.45), plate=(.52, .66)),
    minitruck=dict(skirt=0, also=True, cabin=.60, doors=(9., 9., 9.), file="mini-cargo-truck", size=(4.7, 2.12, 2.25), belt=1.36, roof=2.12, wheel=(1.253, -1.261, .402, .83), lamp=(.51, .78, .82, 1.05), spot=[(.645, .935, .105)], tail=(.80, .78, .93, -2.1), plate=(.62, .84)),
    school=dict(bumper=.745, skirt=0, doors=(9., 9., 9.), file="short-school-bus", size=(6.8, 2.5, 3.2), belt=1.86, roof=2.57, wheel=(2.498, -1.653, .60, 1.20), lamp=(.66, .90, .85, 1.02), spot=[(.785, .935, .080)], tail=(.92, 1.27, 1.45, -3.2), plate=(.72, .75), paint="fixed"),
    box=dict(skirt=0, cabin=.95, doors=(9., 9., 9.), file="refrigerated-delivery-van", size=(5.9, 2.5, 3.35), belt=1.34, roof=2.10, wheel=(1.953, -1.631, .462, 1.04), lamp=(.51, .93, .83, 1.10), spot=[(.66, .97, .058), (.80, .95, .046)], tail=(.98, .72, 1.05, -2.8), plate=(.68, .66), badge=(.10, .84, 1.0), paint="fixed"))

# Window outlines in metres, by hand: side in (x, z); front in (|y|, .8 z - .6 x) and rear in (|y|, .8 z + .6 x). Points marked 1 lie on a smooth curve, the others are corners; where rear is missing it comes from the texture.
WINDOWS = dict(
    sedan=dict(side=[[(-1.275, 1.19), (-1.0, 1.323, 1), (-.747, 1.38, 1), (-.38, 1.403, 1), (.053, 1.397, 1), (.287, 1.337, 1), (.587, 1.155, 1), (.885, .972), (0, 1.02, 1), (-1.15, 1.053)]],
        front=[[(0, .905), (.627, .903), (.70, .55, 1), (.765, .24, 1), (.755, .16), (0, .135)]]),
    coupe=dict(side=[[(-1.247, 1.133), (-1.047, 1.233, 1), (-.78, 1.297, 1), (-.5, 1.32, 1), (-.147, 1.327, 1), (.12, 1.293, 1), (.387, 1.177, 1), (.787, .933), (.453, .95, 1), (0, .987, 1), (-.5, 1.013, 1), (-1.113, 1.043)]],
        front=[[(0, .89), (.667, .887), (.753, .56, 1), (.817, .243), (.727, .205, 1), (0, .19)]], rear=[[(0, .38), (.57, .36), (.62, .1, 1), (.61, -.195), (0, -.225)]]),
    hatch=dict(side=[[(-1.29, 1.30), (-1.17, 1.357, 1), (-.92, 1.403, 1), (-.453, 1.43, 1), (-.053, 1.407, 1), (.213, 1.317, 1), (.48, 1.173, 1), (.70, .975), (.41, .99, 1), (-.32, 1.027, 1), (-1.0, 1.068, 1), (-1.11, 1.09, 1), (-1.21, 1.18, 1)]],
        front=[[(0, .99), (.603, 1.0), (.677, .7, 1), (.737, .3, 1), (.69, .24), (0, .25)]], rear=[[(0, .133), (.59, .147), (.637, -.143), (0, -.23)]]),
    wagon=dict(side=[[(-1.737, 1.077), (-1.58, 1.2, 1), (-1.363, 1.293, 1), (-1, 1.353, 1), (-.5, 1.37, 1), (-.097, 1.363, 1), (.137, 1.3, 1), (.437, 1.143, 1), (.67, 1.003), (-.297, 1.02, 1), (-1, 1.053, 1)]],
        front=[[(0, 1.0), (.62, 1.0), (.743, .7, 1), (.81, .4, 1), (.787, .327), (0, .28)]], rear=[[(0, -.157), (.557, -.15), (.637, -.407), (0, -.473)]]),
    mini=dict(side=[[(-1.257, 1.085), (-1.24, 1.16, 1), (-1.19, 1.247, 1), (-1.04, 1.397, 1), (-.823, 1.463, 1), (-.57, 1.487), (-.57, 1.05)], [(-.483, 1.487), (-.123, 1.48, 1), (.143, 1.43, 1), (.343, 1.33, 1), (.477, 1.213, 1), (.517, 1.027), (-.483, 1.053)]],
        front=[[(0, 1.04), (.55, 1.05), (.643, .71, 1), (.703, .293), (.62, .24, 1), (0, .19)]], rear=[[(0, .25), (.47, .24), (.52, .05, 1), (.48, -.13), (0, -.15)]]),
    taxi=dict(side=[[(-1.297, 1.21), (-1.18, 1.3, 1), (-.913, 1.403, 1), (-.613, 1.45, 1), (-.247, 1.457, 1), (.053, 1.423, 1), (.32, 1.327, 1), (.587, 1.177, 1), (.86, 1.003), (.487, 1.023, 1), (-.247, 1.047, 1), (-1.247, 1.077)]],
        front=[[(0, .985), (.66, .997), (.733, .69, 1), (.797, .357, 1), (.783, .23), (0, .20)]], rear=[[(0, .44), (.597, .447), (.663, .22, 1), (.713, -.11), (0, -.155)]]),
    pickup=dict(side=[[(-.555, 1.455), (-.52, 1.76), (0, 1.767, 1), (.5, 1.757, 1), (.737, 1.697, 1), (1.003, 1.52, 1), (1.19, 1.337), (0, 1.36, 1), (-.263, 1.377, 1)]],
        front=[[(0, .91), (.72, .927), (.837, .263), (0, .20)]], rear=[[(0, .975), (.69, .965), (.82, .60), (0, .58)]]),
    minibus=dict(side=[[(-2.193, 1.375), (-2.087, 1.63, 1), (-1.937, 1.813, 1), (-1.72, 1.873, 1), (-1.32, 1.89, 1), (0, 1.89, 1), (.28, 1.853, 1), (.58, 1.747, 1), (.98, 1.513, 1), (1.34, 1.223), (1.0, 1.263, 1), (0, 1.303, 1), (-1.5, 1.353, 1)]],
        front=[[(0, 1.083), (.76, 1.13), (.843, .7, 1), (.887, .333, 1), (.86, .19), (0, .155)]], rear=[[(0, .20), (.68, .197), (.757, -.053, 1), (.78, -.353, 1), (.747, -.47), (0, -.495)]]),
    crossover=dict(side=[[(-1.58, 1.32), (-1.397, 1.44, 1), (-1.213, 1.517, 1), (-.863, 1.557, 1), (-.33, 1.583, 1), (.037, 1.573, 1), (.27, 1.517, 1), (.503, 1.39, 1), (.837, 1.147), (0, 1.173, 1), (-.863, 1.22, 1), (-1.25, 1.25, 1)]],
        front=[[(0, 1.03), (.607, 1.055), (.69, .73, 1), (.747, .447, 1), (.713, .305), (0, .31)]], rear=[[(0, .12), (.56, .15), (.633, -.037, 1), (.625, -.225), (0, -.265)]]),
    esuv=dict(side=[[(-1.39, 1.383), (-1.283, 1.5, 1), (-1.117, 1.563, 1), (-.783, 1.613, 1), (-.25, 1.633, 1), (.05, 1.627, 1), (.283, 1.557, 1), (.55, 1.39, 1), (.883, 1.15), (.5, 1.173, 1), (-.383, 1.213, 1), (-.95, 1.25, 1), (-1.217, 1.313, 1)]],
        front=[[(0, 1.04), (.663, 1.07), (.747, .727, 1), (.82, .36, 1), (.813, .287), (.487, .217, 1), (0, .165)]], rear=[[(0, .12), (.633, .16), (.71, -.03, 1), (.69, -.19), (0, -.21)]]),
    bigsuv=dict(side=[[(-1.703, 1.395), (-1.647, 1.56, 1), (-1.513, 1.687, 1), (-1.263, 1.727, 1), (-.497, 1.747, 1), (.17, 1.743, 1), (.403, 1.693, 1), (.603, 1.543, 1), (.92, 1.257), (.37, 1.28, 1), (-.497, 1.307, 1), (-1.297, 1.35, 1)]],
        front=[[(0, 1.07), (.66, 1.097), (.737, .773, 1), (.817, .367), (.70, .33, 1), (0, .33)]], rear=[[(0, .14), (.607, .173), (.63, -.02, 1), (.61, -.21), (0, -.235)]]),
    offroad=dict(side=[[(-1.85, 1.357), (-1.79, 1.78), (-1.177, 1.787), (-1.183, 1.357)], [(-1.01, 1.777), (.43, 1.787), (.79, 1.315), (-1.01, 1.317)]],
        front=[[(0, 1.08), (.707, 1.12), (.80, .483), (.49, .435, 1), (0, .44)]], rear=[[(0, .28), (.72, .28), (.80, -.21), (0, -.21)]]),
    compact=dict(side=[[(-1.43, 1.117), (-1.24, 1.283, 1), (-1.1, 1.357, 1), (-.79, 1.413, 1), (-.423, 1.427, 1), (-.057, 1.417, 1), (.177, 1.357, 1), (.443, 1.223, 1), (.843, .973), (.5, .983, 1), (0, 1.013, 1), (-.69, 1.057, 1)]],
        front=[[(0, .94), (.637, .925), (.677, .623, 1), (.707, .29), (.4, .19, 1), (0, .165)]], rear=[[(0, .145), (.55, .173), (.59, -.027, 1), (.605, -.2), (0, -.265)]]),
    hothatch=dict(side=[[(-1.313, 1.16, 1), (-1.233, 1.267, 1), (-1.083, 1.343, 1), (-.783, 1.383, 1), (-.45, 1.4, 1), (-.017, 1.393, 1), (.183, 1.36, 1), (.417, 1.233, 1), (.80, .925), (.5, .935, 1), (-.5, .987, 1), (-1.083, 1.027)]],
        front=[[(0, .95), (.59, .962), (.663, .61, 1), (.73, .243, 1), (.69, .17), (0, .155)]], rear=[[(0, .07), (.583, .095), (.633, -.077, 1), (.61, -.275), (0, -.31)]]),
    fastback=dict(side=[[(-1.19, 1.133), (-.94, 1.233, 1), (-.607, 1.3, 1), (-.307, 1.317, 1), (.027, 1.307, 1), (.227, 1.247, 1), (.493, 1.107, 1), (.777, .963), (.393, .97, 1), (-.407, .99, 1), (-1.023, 1.03)]],
        front=[[(0, .945), (.67, .92), (.753, .553, 1), (.803, .255), (.5, .187, 1), (0, .13)]], rear=[]),
    saloon=dict(side=[[(-1.433, 1.217), (-1, 1.373, 1), (-.683, 1.433, 1), (-.283, 1.453, 1), (.083, 1.443, 1), (.35, 1.377, 1), (.683, 1.193, 1), (.95, .995), (.5, 1.03, 1), (-.5, 1.073, 1), (-1.31, 1.093)]],
        front=[[(0, .93), (.653, .937), (.727, .587, 1), (.77, .253, 1), (.753, .13), (0, .12)]]),
    classic=dict(side=[[(-1.157, 1.007), (-.867, 1.447), (-.29, 1.453), (-.29, 1.0)], [(-.21, 1.453), (.317, 1.453), (.84, 1.0), (-.21, 1.0)], [(-1.44, 1.06), (-1.4, 1.15), (-1.15, 1.15), (-1.207, 1.06)]],
        front=[[(0, .915), (.653, .93), (.833, .29), (0, .25)]], rear=[[(0, .50), (.623, .485), (.767, -.023), (0, -.045)]]),
    boxy=dict(side=[[(-1.617, 1.273), (-1.5, 1.712), (-.94, 1.72), (-1.01, 1.273)], [(-.833, 1.235), (-.783, 1.693), (-.22, 1.697), (-.23, 1.235)], [(-.10, 1.235), (-.10, 1.697), (.367, 1.697), (.72, 1.235)]],
        front=[[(0, 1.11), (.597, 1.123), (.703, .523), (0, .50)]], rear=[[(0, .40), (.61, .393), (.627, -.03), (0, -.05)]]),
    mpv=dict(side=[[(-1.957, 1.18), (-1.863, 1.44, 1), (-1.747, 1.573, 1), (-1.547, 1.633, 1), (-1, 1.663, 1), (-.163, 1.673, 1), (.17, 1.64, 1), (.503, 1.507, 1), (1.187, 1.08), (.503, 1.107, 1), (-1, 1.16, 1)]],
        front=[[(0, .94), (.687, .978), (.753, .667, 1), (.827, .283, 1), (.803, .16), (.503, .09, 1), (0, .09)]], rear=[[(0, .14), (.623, .143), (.713, -.073, 1), (.78, -.335), (0, -.42)]]),
    panel=dict(side=[[(-.32, 1.285), (-.32, 1.86), (0, 1.863, 1), (.3, 1.813, 1), (.533, 1.673, 1), (.79, 1.49, 1), (.865, 1.36, 1), (.845, 1.245)]], front=[[(0, 1.15), (.687, 1.198), (.753, .86, 1), (.793, .46, 1), (.77, .327, 1), (.653, .21, 1), (.32, .127, 1), (0, .09)]], rear=[]),
    kei=dict(side=[[(-1.27, 1.317), (-1.27, 1.85), (-.197, 1.85), (-.197, 1.317)], [(.08, 1.85), (.80, 1.85), (.88, 1.69, 1), (.95, 1.5, 1), (.985, 1.317), (.08, 1.317)]], front=[[(0, .93), (.663, .97), (.723, .357), (0, .31)]], rear=[[(0, .615), (.603, .61), (.603, .133), (0, .133)]]),
    minitruck=dict(side=[[(.855, 1.537), (.855, 2.085), (1.68, 2.08), (1.87, 1.77, 1), (1.975, 1.40), (1.66, 1.515, 1), (1.5, 1.54, 1)]], front=[[(0, .62), (.673, .615), (.747, .25, 1), (.743, -.26), (0, -.28)]], rear=[]),
    school=dict(side=[[(-3.0, 1.884), (-3.0, 2.55), (-2.04, 2.55), (-2.04, 1.884)], [(-1.86, 1.884), (-1.86, 2.55), (-.868, 2.55), (-.868, 1.884)], [(-.70, 1.884), (-.70, 2.55), (.333, 2.55), (.333, 1.884)], [(.58, 1.62), (.58, 2.488), (.98, 2.488), (.98, 1.62)], [(1.147, 1.62), (1.147, 2.488), (1.574, 2.488), (1.574, 1.62)], [(.58, .51), (.58, 1.488), (.98, 1.488), (.98, .51)], [(1.147, .51), (1.147, 1.488), (1.574, 1.488), (1.574, .51)]],
        front=[[(.025, .94), (1.12, .935), (1.12, .32), (.025, .32)]], rear=[[(.12, .02), (.90, .02), (.90, -.42), (.12, -.42)]]),
    box=dict(side=[[(1.02, 2.045), (1.46, 2.045), (1.63, 1.92, 1), (1.82, 1.675, 1), (1.995, 1.38), (1.085, 1.44)]], front=[[(0, .72), (.784, .735), (.845, .35, 1), (.898, -.118), (.48, -.22, 1), (0, -.24)]], rear=[]))

# What is on the nose, by hand, in (|y|, z), later over earlier: gloss for grilles, dark for plastic, lens, left (the indicator), chrome. Outlines as above, 3 numbers for a round lamp, B(...) for a box.
B = lambda y0, y1, z0, z1: [(y0, z1), (y1, z1), (y1, z0), (y0, z0)]
LIP = lambda z, y=.6: [(0, z), (y * .8, z), (y, z - .035), (y, .05), (0, .05)]
NOSE = dict(
    sedan=[("gloss", [[(0, .705), (.41, .70), (.49, .645), (.41, .545, 1), (.31, .505, 1), (0, .49)], [(0, .36), (.37, .35), (.49, .265), (0, .25)], [(.51, .37), (.62, .42, 1), (.765, .42), (.855, .315), (.60, .31)]]),
        ("lens", [[(.505, .69), (.66, .75, 1), (.845, .80), (.87, .74, 1), (.845, .65, 1), (.76, .625, 1), (.565, .62)], (.73, .37, .035)]), ("chrome", [B(0, .44, .59, .608), B(0, .46, .645, .663), B(0, .39, .535, .553)])],
    coupe=[("gloss", [[(0, .70), (.36, .69), (.49, .59), (.44, .565), (0, .56)], [(0, .43), (.475, .43), (.44, .33, 1), (.38, .285, 1), (0, .28)], [(.685, .43), (.88, .455), (.905, .30), (.64, .295), (.66, .36, 1)]]),
        ("lens", [[(.525, .71), (.68, .765, 1), (.865, .78, 1), (.905, .73, 1), (.885, .67, 1), (.80, .65, 1), (.63, .655, 1)]]), ("dark", [LIP(.235)])],
    hatch=[("gloss", [[(0, .71), (.24, .73, 1), (.405, .74), (.37, .65, 1), (.30, .605, 1), (0, .60)], [(0, .44), (.51, .44), (.45, .33, 1), (.38, .28, 1), (0, .275)], [(.59, .435), (.72, .435), (.815, .305), (.53, .29)]]),
        ("lens", [[(.47, .655), (.54, .755), (.70, .79, 1), (.82, .80), (.815, .72, 1), (.76, .65, 1)], (.675, .37, .04)]), ("dark", [LIP(.23)])],
    wagon=[("gloss", [[(0, .43), (.41, .43), (.45, .35, 1), (.50, .25), (0, .235)], [(.56, .47), (.86, .49), (.87, .23), (.70, .215), (.58, .30, 1)]]), ("lens", [[(.49, .69), (.62, .715, 1), (.92, .745), (.90, .685, 1), (.80, .65, 1), (.53, .655)]]), ("dark", [B(0, .9, .05, .20)])],
    mini=[("gloss", [[(0, .66), (.30, .655, 1), (.395, .635), (.33, .59, 1), (0, .57)], [(0, .42), (.43, .42), (.43, .34, 1), (.36, .31, 1), (0, .30)]]), ("lens", [(.605, .745, .13), (.575, .37, .045)])],
    taxi=[("gloss", [[(0, .825), (.50, .82), (.55, .78), (.50, .70, 1), (.36, .645, 1), (0, .64)], [(0, .48), (.77, .475), (.83, .44, 1), (.865, .345), (0, .345)]]),
        ("lens", [[(.51, .81), (.87, .845), (.87, .74, 1), (.80, .70, 1), (.62, .69, 1), (.53, .73, 1)]]), ("chrome", [B(0, .47, .685, .703), B(0, .49, .745, .763)]), ("dark", [[(0, .30), (.5, .295), (.9, .235), (.9, .05), (0, .05)]])],
    pickup=[("gloss", [[(0, .77), (.42, .77, 1), (.85, .815), (.84, .77), (.6, .715, 1), (0, .71)]]), ("dark", [[(0, .63), (.55, .635), (.70, .595), (1.05, .595), (1.05, .05), (0, .05)]])],
    minibus=[("gloss", [[(0, 1.03), (.50, 1.02), (.48, .88, 1), (.41, .81, 1), (0, .775)], [(0, .53), (.90, .53), (.895, .45, 1), (.84, .405, 1), (0, .395)]]),
        ("lens", [[(.57, 1.035), (.75, 1.05, 1), (.94, 1.06), (.96, .96, 1), (.945, .86, 1), (.86, .835, 1), (.70, .865, 1), (.535, .86)], (.80, .47, .042)]), ("chrome", [B(0, .46, .855, .875), B(0, .48, .93, .95)]), ("dark", [LIP(.315, 1.05)])],
    crossover=[("gloss", [[(0, .915), (.35, .91), (.45, .80), (.37, .70), (0, .70)], [(.58, .64), (.67, .67, 1), (.79, .67), (.83, .50), (.72, .505, 1), (.50, .56)]]), ("lens", [[(.44, .915), (.62, .955, 1), (.82, .99), (.845, .93, 1), (.80, .86), (.55, .86)], (.765, .615, .032)]),
        ("dark", [[(0, .655), (.255, .655), (.30, .575), (.42, .565), (.50, .47), (.60, .445), (.98, .445), (.98, .05), (0, .05)]]), ("chrome", [B(0, .36, .755, .772), B(0, .40, .83, .847)])],
    esuv=[("lens", [[(.45, .87), (.66, .905, 1), (.87, .945), (.85, .87, 1), (.81, .84, 1), (.54, .83)]]), ("dark", [[(0, .67), (.27, .67), (.31, .54), (.47, .52, 1), (.68, .41), (1.0, .41), (1.0, .05), (0, .05)]]), ("gloss", [[(.74, .60), (.81, .695), (.86, .60, 1), (.86, .485), (.80, .53, 1)]]), ("chrome", [B(0, .46, .878, .90)])],
    bigsuv=[("gloss", [[(0, 1.115), (.475, 1.115), (.475, .83), (.44, .81), (0, .81)], [(.70, .815), (.88, .82), (.88, .61), (.72, .61), (.65, .69), (.55, .705), (.55, .75), (.68, .755)]]), ("lens", [[(.55, 1.115), (.88, 1.12), (.87, 1.01), (.55, 1.01)]]),
        ("dark", [[(0, .69), (.45, .69), (.56, .65, 1), (.64, .56, 1), (.73, .53), (1.0, .53), (1.0, .05), (0, .05)]]), ("chrome", [B(.56, .86, .71, .735), B(0, .45, .90, .918), B(0, .45, 1.005, 1.023)])],
    offroad=[("gloss", [[(.57, 1.13), (.86, 1.13), (.86, .93), (.60, .93), (.57, .96)]]), ("dark", [[(0, .785), (.55, .785), (.63, .765), (1.1, .765), (1.1, .05), (0, .05)]]), ("lens", [(.73, 1.035, .082), (.80, .675, .038)]), ("chrome", [B(0, .86, 1.125, 1.15)])],
    compact=[("gloss", [[(0, .74), (.51, .74), (.51, .655), (0, .655)], [(0, .43), (.73, .435), (.77, .36), (.78, .30), (0, .28)]]), ("lens", [[(.52, .745), (.66, .785, 1), (.80, .805), (.80, .68, 1), (.77, .645, 1), (.66, .635, 1), (.52, .655)], (.68, .365, .034)]), ("chrome", [B(0, .51, .685, .705)]), ("dark", [LIP(.23, .85)])],
    hothatch=[("gloss", [[(0, .635), (.36, .63), (.39, .60), (.33, .55, 1), (0, .54)], [(0, .44), (.44, .435), (.43, .33, 1), (.50, .25), (.55, .19), (0, .175)], [(.48, .375), (.77, .385), (.84, .20), (.72, .215, 1), (.59, .26)]]),
        ("lens", [[(.40, .625), (.60, .675, 1), (.785, .735), (.77, .62, 1), (.74, .575, 1), (.65, .575, 1), (.58, .60, 1), (.42, .60)], (.665, .31, .036)])],
    fastback=[("lens", [[(.42, .645), (.62, .675, 1), (.86, .72), (.83, .645, 1), (.70, .62, 1), (.50, .62)]]), ("chrome", [B(0, .44, .635, .655)]), ("gloss", [[(0, .325), (.38, .325), (.48, .28, 1), (.60, .215), (0, .215)], [(.76, .42), (.80, .47), (.835, .40, 1), (.84, .28), (.79, .32, 1)]])],
    saloon=[("gloss", [[(0, .825), (.43, .80, 1), (.50, .755), (.45, .66, 1), (.37, .595, 1), (0, .55)], [(0, .42), (.42, .42), (.51, .31), (0, .31)]]), ("lens", [[(.52, .75), (.67, .82, 1), (.85, .84), (.865, .74, 1), (.83, .69, 1), (.72, .67, 1), (.52, .66)], [(.58, .395), (.62, .43), (.77, .43), (.80, .355), (.66, .35)]]),
        ("chrome", [B(0, .40, .62, .64), B(0, .45, .68, .70), B(0, .47, .74, .76)])],
    classic=[("gloss", [B(0, .795, .655, .835)]), ("dark", [B(0, .95, .05, .63)]), ("chrome", [B(0, .80, .632, .655), B(0, .47, .735, .752)]), ("lens", [B(.50, .775, .675, .815)])],
    boxy=[("gloss", [B(0, .82, .855, 1.04)]), ("dark", [B(0, .95, .05, .80)]), ("lens", [B(.49, .69, .885, 1.022)]), ("left", [B(.705, .80, .885, 1.022), B(.48, .665, .665, .73)]), ("chrome", [B(0, .46, .91, .928), B(0, .46, .965, .983)])],
    mpv=[("gloss", [[(0, .855), (.44, .86), (.41, .76, 1), (.35, .715, 1), (0, .695)], [(0, .47), (.85, .475), (.82, .40, 1), (.78, .38, 1), (0, .37)]]), ("lens", [[(.50, .76), (.545, .88), (.72, .92, 1), (.86, .94), (.90, .85, 1), (.88, .765), (.75, .73, 1)], (.755, .43, .038)]), ("chrome", [B(0, .41, .79, .81)]), ("dark", [LIP(.31, .98)])],
    panel=[("dark", [[(0, .815), (.40, .82), (.55, .845), (1.05, .845), (1.05, .05), (0, .05)]]), ("gloss", [[(0, .97), (.465, .97), (.43, .88, 1), (.38, .86, 1), (0, .855)], [(0, .525), (.43, .525), (.41, .42, 1), (.36, .375, 1), (0, .375)], B(0, .46, .685, .74)]), ("lens", [[(.535, .86), (.56, 1.06, 1), (.62, 1.11, 1), (.80, 1.115, 1), (.86, 1.06, 1), (.87, .86)], (.685, .475, .045)])],
    kei=[("gloss", [[(0, .94), (.40, .94), (.42, .90), (.40, .865), (0, .865)], B(.475, .76, .81, 1.045)]), ("lens", [(.605, .93, .092)]), ("dark", [[(0, .735), (.5, .735), (1., .72), (1., .05), (0, .05)]]), ("gloss", [B(0, .41, .44, .60)]), ("left", [B(.495, .71, .54, .60)])],
    minitruck=[("gloss", [[(0, .855), (.455, .855), (.44, .785), (0, .775)], [(0, .72), (.355, .72), (.33, .675), (0, .675)], (.645, .935, .128)]), ("lens", [(.645, .935, .115)]), ("left", [(.635, .70, .042)])],
    school=[("gloss", [[(0, 1.37), (.47, 1.37), (.48, 1.30), (.47, .85), (0, .84)], B(.66, .92, .83, 1.03)]), ("lens", [(.785, .935, .088)]), ("left", [B(.94, 1.07, .83, 1.02)]), ("dark", [B(0, 1.3, .05, .745)]), ("chrome", [B(0, .43, z, z + .022) for z in (.93, 1.03, 1.13, 1.23)])],
    box=[("gloss", [[(0, 1.0), (.47, 1.0), (.42, .85, 1), (.36, .80, 1), (0, .80)], [(0, .56), (.39, .56), (.34, .47), (0, .46)]]), ("lens", [[(.505, .83), (.60, .98, 1), (.74, 1.08, 1), (.86, 1.11, 1), (.935, 1.06, 1), (.94, .90, 1), (.90, .83)]]), ("chrome", [B(0, .38, .845, .865), B(0, .42, .90, .92), B(0, .44, .95, .97)])])

def glb(path):
    """Positions, normals, texture coordinates, triangles and the images by name."""
    b = open(path, "rb").read(); n = struct.unpack("<I", b[12:16])[0]; d = json.loads(b[20:20 + n]); B = b[28 + n:]
    def acc(i):
        a = d["accessors"][i]; v = d["bufferViews"][a["bufferView"]]; t = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[a["componentType"]]; w = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]] * t().nbytes; s = v.get("byteStride") or w
        r = np.frombuffer(B, np.uint8, s * (a["count"] - 1) + w, v.get("byteOffset", 0) + a.get("byteOffset", 0)); return np.lib.stride_tricks.as_strided(r, (a["count"], w), (s, 1)).copy().view(t)
    p = d["meshes"][0]["primitives"][0]; im = {}
    for i in d["images"]: v = d["bufferViews"][i["bufferView"]]; im[i["name"]] = cv2.cvtColor(cv2.imdecode(np.frombuffer(B, np.uint8, v["byteLength"], v.get("byteOffset", 0)), 1), cv2.COLOR_BGR2RGB)
    P, N, U = (acc(p["attributes"][k]).astype(np.float64) for k in ("POSITION", "NORMAL", "TEXCOORD_0")); turn = lambda v: v[:, [2, 0, 1]]; return turn(P), turn(N), U, acc(p["indices"]).reshape(-1, 3).astype(np.int64), im
def fitted(name, folder):
    c = CARS[name]; P, N, U, F, im = glb(f"{folder}/{c['file']}.glb"); lo, hi = P.min(0), P.max(0); k = np.float64(c["size"]) / (hi - lo); P = (P - [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]) * k; return P, N, U, F, im
def atlas(P, U, F, size):
    """For each texel the place on the car, and whether there is any."""
    G = np.zeros((size, size, 3), np.float32); hit = np.zeros((size, size), bool); T = U[F] * size - .5
    for t, f in zip(T, F):
        lo = np.maximum(np.floor(t.min(0) - .5).astype(int), 0); hi = np.minimum(np.ceil(t.max(0) + .5).astype(int), size - 1)
        if (hi < lo).any(): continue
        x, y = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1)); (a, b), (c, d) = t[1] - t[0], t[2] - t[0]; det = a * d - b * c
        if abs(det) < 1e-9: continue
        u, v = x - t[0, 0], y - t[0, 1]; q, r = (u * d - v * c) / det, (v * a - u * b) / det; e = 1. / max(np.sqrt(abs(det)), 1.); k = (q > -e) & (r > -e) & (q + r < 1 + e)
        if k.any(): q, r = np.clip(q[k], 0, 1)[:, None], np.clip(r[k], 0, 1)[:, None]; G[y[k], x[k]] = P[f[0]] * (1 - q - r) + P[f[1]] * q + P[f[2]] * r; hit[y[k], x[k]] = True
    return G, hit
def masks(c, G, hit, rgb):
    """How much each texel is paint, and how much it is bright and without colour; both smoothed."""
    rgb = cv2.GaussianBlur(np.float32(rgb) / 255, (0, 0), .8); v = rgb.max(-1); s = (v - rgb.min(-1)) / (v + 1e-3); L, W, _ = c["size"]
    side = hit & (np.abs(G[..., 0]) < L * .15) & (G[..., 2] > c["belt"] * .55) & (G[..., 2] < c["belt"] * .85) & (np.abs(G[..., 1]) > W * .3); ref = np.median(rgb[side], 0); chroma = ref / ref.sum() - 1 / 3
    if np.linalg.norm(chroma) > .06: d = rgb / (rgb.sum(-1, keepdims=True) + 1e-3) - 1 / 3; along = d @ chroma / (chroma @ chroma); sat = 1 - ref.min() / ref.max(); paint = (along > .40) & (s > .42 * sat) if np.linalg.norm(chroma) > .15 else along > .20
    else: paint = (v > .50) & (s < .3)
    if c.get("also"): paint |= (v > .5) & (s < .3)                             # two colours, of which one is white
    red = (rgb[..., 0] > .35) & (rgb[..., 0] > 1.6 * rgb[..., 2]) & (rgb[..., 0] > 1.6 * rgb[..., 1]) & (G[..., 0] < -L * .3); paint |= red        # the smeared tail lamps are drawn anew
    def smooth(m, sigma): w = np.float32(hit); return cv2.GaussianBlur(np.float32(m) * w, (0, 0), sigma) / (cv2.GaussianBlur(w, (0, 0), sigma) + 1e-6)
    paint = cv2.medianBlur(np.uint8(paint), 5)
    for value in (1, 0):                                                     # islands of a few square centimetres are noise
        n, l, st, _ = cv2.connectedComponentsWithStats(np.uint8((paint == value) & hit), connectivity=4); little = st[:, 4] < 160; little[0] = False; paint[little[l]] = 1 - value
    d = np.float32(1 - paint) * hit; d = np.minimum(cv2.distanceTransform(np.uint8(paint == 0) | np.uint8(~hit), cv2.DIST_L2, 5), 12.) - np.minimum(cv2.distanceTransform(np.uint8(paint == 1) | np.uint8(~hit), cv2.DIST_L2, 5), 12.)
    return .5 - smooth(d, 3.) / 24, smooth((v > .42) & (s < .25), 1.)

class Cut:
    """A mesh whose corners carry numbers (columns of A); it can be cut where one of them passes through zero."""
    def __init__(o, P, F, uv): o.P, o.F, o.uv = P, F, uv                 # uv: (n, 3, 2), for each corner of each triangle
    def split(o, need, longest):
        """Halves the edges longer than `longest` of the triangles in `need`."""
        E = np.sort(np.stack([o.F, np.roll(o.F, -1, 1)], -1), -1); l = np.linalg.norm(o.P[E[..., 0]] - o.P[E[..., 1]], axis=-1); key = E[..., 0] * len(o.P) + E[..., 1]; cut = np.unique(key[need][l[need] > longest]); return o.apply(key, cut, np.full(len(cut), .5))
    def apply(o, key, cut, at, first=None):
        """Puts a corner on each edge of `cut` (keys low * n + high), at `at` of the way from low to high, and splits the triangles there."""
        n = len(o.P); a, b = cut // n, cut % n; o.P = np.r_[o.P, o.P[a] * (1 - at[:, None]) + o.P[b] * at[:, None]]; i = np.searchsorted(cut, key); i = np.minimum(i, max(len(cut) - 1, 0)); on = cut[i] == key if len(cut) else np.zeros(key.shape, bool); new = np.where(on, i + n, -1)
        t = np.where(on, at[i] if len(cut) else 0, 0); low = o.F <= np.roll(o.F, -1, 1); t = np.where(low, t, 1 - t)[..., None]; muv = o.uv * (1 - t) + np.roll(o.uv, -1, 1) * t; k = on.sum(1); Fs, us, src = [o.F[k == 0]], [o.uv[k == 0]], [np.where(k == 0)[0]]
        for c in (1, 2, 3):
            idx = np.where(k == c)[0]
            if not len(idx): continue
            r = np.argmax(on[idx], 1) if c == 1 else np.argmin(on[idx], 1) + 1 if c == 2 else np.zeros(len(idx), int); g = lambda x: np.take_along_axis(x[idx], ((r[:, None] + np.arange(3)) % 3).reshape(len(idx), 3, *[1] * (x.ndim - 2)), 1); V, M, u, m = g(o.F), g(new), g(o.uv), g(muv)
            # corners 0 1 2 = V, 3 4 5 = the new ones on the edges 01 12 20
            J, Q = np.c_[V, M], np.concatenate([u, m], 1)
            if c == 1: parts = [(0, 3, 2), (3, 1, 2)]
            elif c == 2:                                                     # edges 01 and 12 are cut
                parts = None; d = np.linalg.norm(o.P[J[:, 3]] - o.P[J[:, 2]], axis=1) < np.linalg.norm(o.P[J[:, 0]] - o.P[J[:, 4]], axis=1)
                for w, ps in ((d, [(3, 1, 4), (0, 3, 2), (3, 4, 2)]), (~d, [(3, 1, 4), (0, 3, 4), (0, 4, 2)])):
                    for p in ps: Fs.append(J[w][:, p]); us.append(Q[w][:, p]); src.append(idx[w])
            else: parts = [(0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5)]
            for p in parts or []: Fs.append(J[:, p]); us.append(Q[:, p]); src.append(idx)
        o.F, o.uv = np.concatenate(Fs), np.concatenate(us); return np.concatenate(src)
    def along(o, f):
        """Cuts where f (one number for each corner) changes sign. Returns f of all corners after it, exactly 0 on the cut, and the triangle each one comes from."""
        size = np.abs(f).max() + 1e-9; f = np.where(np.abs(f) < 1e-5 * size, 0., f); n = len(o.P); E = np.sort(np.stack([o.F, np.roll(o.F, -1, 1)], -1), -1); key = E[..., 0] * n + E[..., 1]; x = f[E[..., 0]] * f[E[..., 1]] < 0; cut = np.unique(key[x]); a, b = f[cut // n], f[cut % n]; src = o.apply(key, cut, a / (a - b)); return np.r_[f, np.zeros(len(cut))], src
def weld(P, F):
    _, i, inv = np.unique(np.round(P, 4), axis=0, return_index=True, return_inverse=True); return P[i], inv.reshape(-1)[F]
def smooth(P, F, rounds=2):
    """Takes out the small dents (Taubin)."""
    n = len(P); i, j = np.r_[F.ravel(), np.roll(F, -1, 1).ravel()], np.r_[np.roll(F, -1, 1).ravel(), F.ravel()]; A = coo_matrix((np.ones(len(i)), (i, j)), (n, n)).tocsr(); A.data[:] = 1; A = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(rounds):
        for k in (.5, -.53): P = P + k * (A @ P - P)
    return P
def fair(P, F, wave=.42, turn=11., most=.022):
    """Takes the dents out of the panels, which paint shows in every reflection: the smoothest skin near the old one, waves shorter than `wave` metres go. Where the skin turns by
    more than about `turn` degrees within a few centimetres (edges, lamps, mirrors) it stays as it is. No point moves further than `most`."""
    n = len(P); i, j = np.r_[F.ravel(), np.roll(F, -1, 1).ravel()], np.r_[np.roll(F, -1, 1).ravel(), F.ravel()]; G = coo_matrix((np.ones(len(i)), (i, j)), (n, n)).tocsr(); G.data[:] = 1; G = diags(1 / np.maximum(np.asarray(G.sum(1)).ravel(), 1)) @ G; old = P
    for again in range(2):
        N = normals(P, F); S = N
        for _ in range(3): S = G @ S * .5 + S * .5
        S /= np.linalg.norm(S, axis=1, keepdims=True) + 1e-12; tree = cKDTree(P); near = tree.query(P, 24, distance_upper_bound=.05)[1]; ok = near < n; bend = np.degrees(np.arccos(np.clip(np.einsum("nd,nkd->nk", S, S[np.where(ok, near, 0)]), -1, 1))) * ok; bend = np.sort(bend, 1)[:, -4]; s = np.exp(-(bend / turn) ** 4)
        for _ in range(3): s = np.minimum(s, G @ s)                          # a soft border between what is kept and what is smoothed
        I, J, W = [], [], []; area = np.zeros(n)
        for k in range(3):
            a, b, c = F[:, k], F[:, (k + 1) % 3], F[:, (k + 2) % 3]; u, v = P[b] - P[a], P[c] - P[a]; x = np.linalg.norm(np.cross(u, v), axis=1); cot = np.clip((u * v).sum(1) / np.maximum(x, 1e-12), .02, 8.) / 2; I += [b, c]; J += [c, b]; W += [cot, cot]; np.add.at(area, a, x / 6)
        w = coo_matrix((np.concatenate(W), (np.concatenate(I), np.concatenate(J))), (n, n)).tocsr(); L = diags(np.asarray(w.sum(1)).ravel()) - w; area = np.maximum(area, np.quantile(area, .05)); A = diags(area); B = L.T @ diags(s ** 2 / area) @ L; keep = 1 + 400 * (1 - s) ** 2
        Q = splu((A @ diags(keep) + (wave / (2 * np.pi)) ** 4 * B).tocsc()).solve((area * keep)[:, None] * old); D = Q - old; d = np.linalg.norm(D, axis=1, keepdims=True); P = old + D * np.minimum(1, most / np.maximum(d, 1e-9))
    return P
PX = .005
def curves(m, tol, corner):
    """The outlines of a mask drawn anew with as few smooth curves as stay within `tol` metres of them, meeting only in real corners (found over `corner` metres). Twice as fine, 255 inside."""
    def fit(p, a, b):
        """A cubic through p[a:b + 1] with its ends held, halved at the worst place while it is too far off."""
        q = p[a:b + 1]; d = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; t = d / d[-1] if d[-1] else d; line = q[0] + (q[-1] - q[0]) * t[:, None]
        if len(q) < 4: return line
        B = np.stack([t * (1 - t), t * (1 - t) * (2 * t - 1)], 1); r = line + B @ np.linalg.lstsq(B, q - line, rcond=None)[0]; e = np.hypot(*(r - q).T); w = int(np.clip(e.argmax(), 4, len(q) - 5)) if len(q) > 9 else 0
        return r if e.max() * PX < tol or not w else np.r_[fit(p, a, a + w)[:-1], fit(p, a + w, b)]
    out = np.zeros((m.shape[0] * 2, m.shape[1] * 2), np.uint8); found, tree = cv2.findContours(cv2.resize(m * 255, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR) // 128, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    for c, h in zip(found, tree[0] if len(found) else []):
        p = c[:, 0].astype(float) / 2; n = len(p); k = max(int(corner / PX * 2), 3)
        if n < 4 * k: cv2.drawContours(out, [c], -1, 255 if h[3] < 0 else 0, -1); continue
        g = np.exp(-.5 * (np.arange(-9, 10) / 3.) ** 2); g /= g.sum(); p = np.stack([np.convolve(np.r_[p[-9:, j], p[:, j], p[:9, j]], g, "valid") for j in (0, 1)], 1)
        u, v = p - np.roll(p, k, 0), np.roll(p, -k, 0) - p; turn = np.abs(np.arctan2(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0], (u * v).sum(1))); at = []
        for i in np.argsort(-turn):
            if turn[i] < .55: break
            if all(min(abs(i - j), n - abs(i - j)) > k for j in at): at.append(int(i))
        if len(at) < 2: i = at[0] if at else int(p[:, 0].argmin()); at = [i, int(np.hypot(*(p - p[i]).T).argmax())]
        at = sorted(at); p2 = np.r_[p, p]; r = np.concatenate([fit(p2, a, b)[:-1] for a, b in zip(at, at[1:] + [at[0] + n])]); cv2.fillPoly(out, [np.int32(np.round((r * 2 + .5) * 256))], 255 if h[3] < 0 else 0, cv2.LINE_8, 8)
    return out
class View:
    """The skin seen from one direction. The texture has seams where the outline of a window jumps; seen from outside there are none, so the outlines are cleaned here."""
    def __init__(o, axes, facing): o.axes, o.facing = np.float64(axes), facing
    def at(o, p): return p @ o.axes.T
    def outline(o, p, n, dark, keep, close, least, blur, tol=.011, corner=.07):
        """p, n, dark: samples of the skin, their normals, how much each is not paint. Leaves in o.D the distance outside the cleaned dark areas, in metres."""
        k = keep & (o.facing(n) > 0); q = o.at(p[k]); q = np.r_[q, q * [-1, 1]] if o.axes[0, 1] else q; w = np.tile(dark[k], len(q) // max(k.sum(), 1)); o.lo = q.min(0) - .2; size = np.int64((q.max(0) + .2 - o.lo) / PX) + 1; i = np.int64((q - o.lo) / PX)
        sm = np.zeros(size[::-1], np.float32); c = sm.copy(); np.add.at(sm, (i[:, 1], i[:, 0]), w); np.add.at(c, (i[:, 1], i[:, 0]), 1); g = lambda a: cv2.GaussianBlur(a, (0, 0), 1.6); seen = g(c) > .02; m = np.uint8((g(sm) / (g(c) + 1e-6) > .5) & seen)
        disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(r / PX) + 1,) * 2); m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, disc(close)), cv2.MORPH_OPEN, disc(close * .5))
        for v in (0, 1):
            _, l, st, _ = cv2.connectedComponentsWithStats(np.uint8(m == v), connectivity=4); little = st[:, 4] * PX * PX < least; little[0] = False; m[little[l]] = 1 - v
        m = np.uint8(curves(m, tol, corner) > 127); d = lambda a: cv2.distanceTransform(a, cv2.DIST_L2, 5); o.D = cv2.resize(cv2.GaussianBlur(np.clip(d(1 - m) - d(m), -80, 80) / 2, (0, 0), 2 * blur / PX), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA) * PX; return o
    def drawn(o, shapes, round=.024):
        """The same from outlines given by hand, with their corners rounded."""
        def line(ps):
            """Straight between corners, a spline where marked points lie between them."""
            ps = [tuple(p) + (0,) * (3 - len(p)) for p in ps]; k = next((i for i, p in enumerate(ps) if not p[2]), 0); ps = ps[k:] + ps[:k + 1]; out = []; run = [ps[0][:2]]
            for p in ps[1:]:
                run.append(p[:2])
                if p[2]: continue
                q = np.float64(run); d = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; out.append(CubicSpline(d, q, bc_type="natural")(np.arange(0, d[-1], .004)) if len(q) > 2 else q[:1]); run = [p[:2]]
            return np.concatenate(out)
        half = lambda ps: [(0, ps[0][1], 1)] + list(ps[1:-1]) + [(0, ps[-1][1], 1)] + [(-p[0], *p[1:]) for p in ps[-2:0:-1]] if o.axes[0, 1] and ps[0][0] == 0 else ps; ls = [np.float64([(p[0] + p[2] * np.cos(a), p[1] + p[2] * np.sin(a)) for a in np.linspace(0, 6.2832, 60)]) if isinstance(p, tuple) else line(half(p)) for p in shapes]
        if not ls: o.D = None; return o
        a = np.concatenate(ls); o.lo = a.min(0) - .3; f = 2 if round > .02 else 4; m = np.zeros(np.int64((a.max(0) + .3 - o.lo) / PX * f)[::-1] + 1, np.uint8); [cv2.fillPoly(m, [np.int32(np.round((l - o.lo) / PX * f * 256))], 1, cv2.LINE_8, 8) for l in ls]
        r = int(round / PX * f); m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)); d = lambda a: cv2.distanceTransform(a, cv2.DIST_L2, 5)
        o.D = cv2.resize(cv2.GaussianBlur(np.clip(d(1 - m) - d(m), -80, 80) / f, (0, 0), 2), None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA) * PX; return o
    def __call__(o, p, n):
        if o.D is None: return np.full(p.shape[:-1], .05)
        q = (o.at(p) - o.lo) / PX - .5; return np.maximum(map_coordinates(o.D, [q[..., 1], q[..., 0]], order=1, mode="nearest"), -.6 * o.facing(n))
def normals(P, F): n = np.zeros_like(P); f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); [np.add.at(n, F[:, k], f) for k in range(3)]; return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
def box(y, z, b, r=.02): """Distance outside a rounded box in the (|y|, z) plane, below 0 inside."""; q = np.stack([np.abs(y - (b[0] + b[1]) / 2) - (b[1] - b[0]) / 2 + r, np.abs(z - (b[2] + b[3]) / 2) - (b[3] - b[2]) / 2 + r], -1); return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0) - r
# rear lamps: how much the upper and the lower edge rise per metre outwards, and how round the corners are
TAIL = dict(sedan=(.10, .22, .03), coupe=(.05, .30, .045), hatch=(.25, -.10, .05), wagon=(.0, .18, .03), mini=(-.12, .12, .07), taxi=(.16, .10, .035), minibus=(.10, .10, .04), crossover=(.18, .30, .04),
    esuv=(.02, .22, .03), bigsuv=(.0, .15, .025), compact=(.10, .25, .05), hothatch=(.22, .02, .06), fastback=(-.05, .12, .035), saloon=(.20, .28, .045), mpv=(.20, -.05, .05), panel=(-.10, .0, .05), box=(0, 0, .05), minitruck=(0, 0, .03))
def make(args):
    name, folder, out = args; c = CARS[name]; P, _, U, F, im = fitted(name, folder); L, W, H = c["size"]; G, hit = atlas(P, U, F, SIZE); fields = masks(c, G, hit, cv2.resize(im["diffuse"], (SIZE, SIZE), interpolation=cv2.INTER_AREA)); uv = U[F]
    P, T = weld(P, F); ok = (T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2]); P = fair(smooth(P, T[ok]), T[ok]); m = Cut(P, T[ok], uv[ok])
    # the left half, without its wheels
    f, _ = m.along(m.P[:, 1].copy()); k = f[m.F].max(1) > 0; m.F, m.uv = m.F[k], m.uv[k]; xf, xr, r, yo = c["wheel"]; q = m.P[m.F]; mid = q.mean(1)
    heavy = name in ("school", "box"); arch = 1.07 if heavy else 1.06; inside = .45 if name == "school" else yo - .36
    if True:                                                                # a clean round arch, also where the body hangs over the wheels
        for step in (.12, .06, .03):
            t = m.P[m.F]; d = np.min([np.hypot(t[..., 0] - x, t[..., 2] - r) for x in (xf, xr)], 0) - r * arch; m.split((np.abs(d).min(1) < .12) & (t[..., 1].mean(1) > yo - .36), step)
        f, _ = m.along(np.min([np.hypot(m.P[:, 0] - x, m.P[:, 2] - r) for x in (xf, xr)], 0) - r * arch); t = m.P[m.F]; k = ~((f[m.F].max(1) <= 1e-9) & (t[..., 1].mean(1) > inside)); m.F, m.uv = m.F[k], m.uv[k]; q = m.P[m.F]; mid = q.mean(1)
    for x in (xf, xr): d = np.hypot(q[..., 0] - x, q[..., 2] - r).max(1); k = ~((d < r * 1.035) & (mid[:, 1] > inside)); m.F, m.uv, q, mid = m.F[k], m.uv[k], q[k], mid[k]
    if "drop" in c: f, _ = m.along(m.P[:, 2] - c["drop"]); t = m.P[m.F].mean(1); k = ~((f[m.F].max(1) <= 1e-9) & (t[:, 1] > .42) & (np.min([np.abs(t[:, 0] - x) for x in (xf, xr)], 0) < r + .22)); m.F, m.uv = m.F[k], m.uv[k]
    pick = lambda f, u: map_coordinates(f, [u[..., 1] * SIZE - .5, u[..., 0] * SIZE - .5], order=1, mode="nearest")
    b = np.float64([(a, e, 1 - a - e) for a in np.linspace(0, 1, 6) for e in np.linspace(0, 1, 6) if a + e < 1.001])
    la = c["lamp"]; lens = c.get("lens") if name == "pickup" else None; spots = lambda p: np.min([np.hypot(p[..., 1] - y, p[..., 2] - z) - s for y, z, s in c["spot"]], 0); ty, t0, t1, tx = c["tail"]
    front = lambda p: L * .5 - .75 - p[..., 0]; up, down, rnd = TAIL.get(name, (0, 0, .025))
    def level_in_lamp(p): d = np.clip(p[..., 1] - ty, 0, .5); a, e = t0 + down * d, t1 + up * d; return t0 + (p[..., 2] - a) / np.maximum(e - a, .03) * (t1 - t0)
    tail = lambda p: np.maximum(box(p[..., 1], level_in_lamp(p), (ty, W, t0, t1), rnd), p[..., 0] - tx)
    # samples all over the skin for the views
    e = np.float64([(i, j, 13 - i - j) for i in range(14) for j in range(14 - i)]) / 13; N = normals(m.P, m.F); u, sp, sn = (np.einsum("bk,nkd->nbd", e, a) for a in (m.uv, m.P[m.F], N[m.F])); dark = np.float32(pick(fields[0], u) < .5).ravel(); sp, sn = sp.reshape(-1, 3), sn.reshape(-1, 3); X, Y, Z = sp.T; cabin = c.get("cabin", -9); upper = lambda q: (q[..., 2] > c["belt"]) & (q[..., 2] < c.get("roof", H)) & (q[..., 1] < W / 2 - .17) & (q[..., 0] > cabin)
    hi = upper(sp); W3 = WINDOWS.get(name, {}); near = lambda q: (q[..., 1] < W / 2 - (0 if name == "school" else .17)) & (q[..., 0] > cabin)
    side, ahead, behind = (v.drawn(W3[k]) if k in W3 else v.outline(sp, sn, dark, hi, close, least, .012) for k, v, close, least in (
        ("side", View([(1, 0, 0), (0, 0, 1)], lambda n: n[..., 1] - .30), c.get("close", .06), .05), ("front", View([(0, 1, 0), (-.6, 0, .8)], lambda n: np.minimum(n[..., 0] - .12, .60 - n[..., 1])), .05, .08), ("rear", View([(0, 1, 0), (.6, 0, .8)], lambda n: np.minimum(-n[..., 0] - .10, .60 - n[..., 1])), .05, .08)))
    looks = lambda n: n[..., 0] - .10; layers = [(k, View([(0, 1, 0), (0, 0, 1)], looks).drawn(v, .006 if k == "chrome" else .012)) for k, v in NOSE[name]]; ahead_of = lambda q: L / 2 - c.get("reach", .9) - q[..., 0]
    nose = lambda q, n: np.min([v(q, n) for _, v in layers], 0)
    def window(q, n):
        w = np.where(near(q), np.minimum(np.minimum(side(q, n), ahead(q, n)), np.where(upper(q) | ("rear" in W3), behind(q, n), .05)), .05)
        if "rear" in c: x0, x1, y0, y1 = c["rear"]; w = np.where((n[..., 2] > .3) & (q[..., 2] > .8), np.minimum(w, box(q[..., 1], q[..., 0], (-9, y0 + (y1 - y0) * np.clip((q[..., 0] - x1) / (x0 - x1), 0, 1), x0, x1), .06)), w)
        return w
    def painted(q, n, a):
        """Above 0 where there is paint: on the nose from the outlines, elsewhere above the bumpers and sills; the texture tells only where the plastic round the wheels, the roof and a chassis are."""
        x, y, z = q[..., 0], q[..., 1], q[..., 2]; k = np.clip((n[..., 0] - .10) / .1, 0, 1) * (x > L / 2 - c.get("reach", .9)) * (z < c["belt"] - .05); level = lambda h: np.clip((z - h) * 20, -.5, .5); clad = c.get("clad", 0)
        low = np.where(x > xf + r * .7, level(c.get("bumper", 0)), np.where(x < xr - r * .7, level(c.get("skirt", 0)), level(c.get("sill", c.get("skirt", .3)) + .02 if clad else 0)))
        if clad: d = np.min([np.hypot(x - v, z - r) for v in (xf, xr)], 0) - r - clad; low = np.minimum(low, np.clip(d * 20, -.5, .5))
        if name == "school": low = np.clip(20 * np.maximum(z - .80, x + 3.2), -.5, .5)
        chassis = name == "minitruck" and z < .72; roof = (z > c.get("roof", H)) & ((y > .5) | (name in ("taxi", "box"))) & ~((name == "box") & (y > .9)); a = np.where(chassis | roof, a, low)
        return a * (1 - k) + 8 * nose(q, n) * k
    for step in (.03, .015, .008):                                           # finer where the materials meet
        u = np.einsum("bk,nkd->nbd", b, m.uv); p = np.einsum("bk,nkd->nbd", b, m.P[m.F]); need = np.zeros(len(m.F), bool)
        nn = np.einsum("bk,nkd->nbd", b, normals(m.P, m.F)[m.F]); w = window(p, nn)
        for g, t in ((painted(p, nn, pick(fields[0], u) - .5), 0), (w, 0), (w, -.016), (pick(fields[1], u), .5)): need |= (g.min(1) < t) & (g.max(1) > t)
        for g in [np.maximum(v(p, nn), ahead_of(p)) for _, v in layers]: need |= (g.min(1) < 0) & (g.max(1) > 0)
        for g in (tail(p), np.maximum(spots(p), front(p))) + ((np.maximum(box(p[..., 1], p[..., 2], lens), front(p)),) if lens else ()): need |= (g.min(1) < 0) & (g.max(1) > 0)
        m.split(need, step * 1.4)
    # what each corner is: the mean over the triangles that meet there
    A = np.zeros((len(m.P), 2)); cnt = np.zeros(len(m.P)); np.add.at(cnt, m.F.ravel(), 1)
    for k in (0, 1): np.add.at(A[:, k], m.F.ravel(), pick(fields[k], m.uv).ravel())
    A /= np.maximum(cnt, 1)[:, None]; A = A - .5; label = np.zeros(len(m.F), int); tags = []
    def layer(f):
        nonlocal A, tags; f, src = m.along(f); n = len(A)                    # carry the numbers over to the new corners
        if len(m.P) > n: A = np.r_[A, np.full((len(m.P) - n, 2), np.nan)]; fix(n)
        tags = [t[src] for t in tags] + [f[m.F].sum(1) < 0]
    def fix(n):
        E = np.zeros((len(m.P), 2)); w = np.zeros(len(m.P)); known = ~np.isnan(A[:, 0]); s = pick(fields[0], m.uv).ravel() - .5, pick(fields[1], m.uv).ravel() - .5; np.add.at(w, m.F.ravel(), 1)
        for k in (0, 1): np.add.at(E[:, k], m.F.ravel(), s[k])
        A[~known] = (E / np.maximum(w, 1)[:, None])[~known]
    layer(window(m.P, normals(m.P, m.F))); layer(window(m.P, normals(m.P, m.F)) + .016); layer(-painted(m.P, normals(m.P, m.F), A[:, 0]));
    posts = [c["doors"][2]] + ([c["doors"][4]] if len(c["doors"]) > 3 and name != "pickup" else []) if name not in ("mini", "kei", "panel", "classic", "boxy", "minitruck", "school", "box") else [9.]; layer(np.ones(len(m.P))); layer(-A[:, 1]); layer(tail(m.P)); layer(tail(m.P) - .012); layer(np.maximum(spots(m.P), front(m.P))); layer(np.maximum(box(m.P[:, 1], m.P[:, 2], lens), front(m.P)) if lens else np.ones(len(m.P)))
    layer(level_in_lamp(m.P) - t0 - (t1 - t0) * .27); layer(m.P[:, 1] - ty - .10); layer(m.P[:, 2] - c.get("skirt", 0)); far = la[0] + .80 * (la[1] - la[0]); layer(far - m.P[:, 1])
    for i, h in enumerate((posts + [9.])[:2]):
        for e in (-1, 1): layer(e * (m.P[:, 0] - h - .10 * (m.P[:, 2] - c["belt"]) * i) - .032)
    layer(m.P[:, 0] + 1.915); layer(box(m.P[:, 1], m.P[:, 0], (-9, *c.get("sunroof", (9, -99, -98))), .08)); bands = (1.81, 1.51, 1.16) if name == "school" else (); [layer(np.abs(m.P[:, 2] - h) - .028) for h in bands]
    for _, v in layers: layer(np.maximum(v(m.P, normals(m.P, m.F)), ahead_of(m.P)))
    opening, deep, paint, post, bright, red, rim, spot, lensed, under, inner, skirt, outer = tags[:13]; post = tags[13] & tags[14] | tags[15] & tags[16]; spare, sunroof = tags[17:19]; stripes = np.any(tags[19:19 + len(bands)], 0) if bands else np.zeros(len(m.F), bool); shapes = tags[19 + len(bands):]; nm = normals(m.P, m.F)[m.F].mean(1); p = m.P[m.F].mean(1); x, y, z = p.T; body = c.get("paint", "paint"); M = np.full(len(p), "dark", "<U8"); roof = c.get("roof", H)
    high = (z > c["belt"]) & (z < roof) & (y < W / 2 - .17) & (x > c.get("glass_x", -9)); low = z < .30; inlamp = (y > la[0]) & (y < la[1]) & (z > la[2]) & (z < la[3]) & (x > L / 2 - .75)
    M[bright & ~high & (x < L / 2 - .9) & (x > xf)] = "chrome"
    M[high] = body; M[(z > roof) & bright & (name == "taxi")] = "white"; M[paint & ~high] = body; M[opening] = "gloss"; M[opening & (side(m.P[m.F].mean(1), nm) < .02)] = c.get("ring", "gloss"); M[deep] = "glass"; M[deep & post & (y > W * .22)] = "gloss"
    M[lensed] = "lens"; M[spot] = "head"; M[rim] = "gloss"; M[red] = "tail"; M[red & under & ~inner] = "left"; M[red & under & inner] = "back"; M[skirt & paint & (x < xr - r)] = "dark"
    for (k, _), t in zip(NOSE[name], shapes): M[t] = k; M[t & outer & (k == "lens") & (z > la[2] - .02) & (name not in ("kei", "offroad", "classic", "boxy", "minitruck", "school"))] = "left"
    M[spot] = "head"
    if name == "boxy": M[spare & (z > .72)] = "dark"                    # the spare wheel
    if name == "school": M[stripes & (x < .42) & ((nm[:, 0] < .3))] = "dark"
    if "sunroof" in c: M[sunroof & (z > roof) & (nm[:, 2] > .6)] = "gloss"
    M[(M == body) & (z < r + .1) & (y < yo - .24) & (x < L / 2 - .4) & (x > .3 - L / 2)] = "dark"
    M[(nm[:, 2] < -.8) & (z < .6) & (M == body)] = "dark"; M[(name == "pickup") & (x < -.95) & (y < .84) & (nm[:, 2] > .6) & (z < 1.25)] = "dark"
    # the other half, wheel wells, number plates
    F2 = m.F[:, ::-1] + len(m.P); V = np.r_[m.P, m.P * [1, -1, 1]]; M = np.r_[M, np.where(M == "left", "right", M)]; T = np.r_[m.F, F2]
    def add(v, f, mat): nonlocal V, T, M; T = np.r_[T, np.asarray(f) + len(V)]; V = np.r_[V, v]; M = np.r_[M, np.full(len(f), mat)]
    def surface(q):
        """y of the skin at the places q in the (x, z) plane, 0 where there is none."""
        a, b, d = (m.P[m.F[:, k]] for k in range(3)); e, f = (b - a)[:, [0, 2]], (d - a)[:, [0, 2]]; det = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]; det[np.abs(det) < 1e-12] = 1e9; res = []
        for w in q: g = w - a[:, [0, 2]]; u, v = (g[:, 0] * f[:, 1] - g[:, 1] * f[:, 0]) / det, (e[:, 0] * g[:, 1] - e[:, 1] * g[:, 0]) / det; k = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6); res.append((a[k, 1] + u[k] * (b - a)[k, 1] + v[k] * (d - a)[k, 1]).max(initial=0))
        return np.float64(res)
    for x in (xf, xr):
        R = r + .05; low = [m.P[(np.abs(m.P[:, 0] - x - s * (R + .06)) < .05) & (m.P[:, 1] > yo - .30), 2].min(initial=r) for s in (1, -1)]; low = np.maximum(low, c.get("sill", 0) - .06); a = np.linspace(np.arcsin(np.clip((low[0] + .03 - r) / R, -.6, .3)), np.pi - np.arcsin(np.clip((low[1] + .03 - r) / R, -.6, .3)), 25); n = len(a); ring = lambda y: np.stack([x + R * np.cos(a), np.full(n, y), r + R * np.sin(a)], 1); y0, y1 = yo - .42, c.get("well", yo - .03); edge = ring(y1)
        for i, t in enumerate(a):                                           # out to the edge of the arch, wherever that is
            q = np.arange(r * arch + .004, R + .13, .008); q = np.stack([x + q * np.cos(t), r + q * np.sin(t)], 1); y = surface(q); k = np.nonzero(y > yo - .16)[0]
            if len(k): edge[i] = q[k[0], 0], y[k[0]] - .006, q[k[0], 1]
        v = np.r_[ring(y0), edge, [[x, y0, r]]]
        f = np.array([t for i in range(n - 1) for t in ((i, i + 1, n + i), (i + 1, n + i + 1, n + i), (2 * n, i + 1, i))]); add(v, f, "well"); add(v * [1, -1, 1], f[:, ::-1], "well")
    def gap(pts, width=.0075):
        q = np.float64(pts); d = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; k = np.linspace(0, d[-1], 26); q = np.stack([np.interp(k, d, q[:, 0]), np.interp(k, d, q[:, 1])], 1); t = np.gradient(q, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); o = np.stack([-t[:, 1], t[:, 0]], 1) * width / 2; a, b = q + o, q - o; ya, yb = surface(a), surface(b)
        v = np.r_[np.c_[a[:, 0], ya + .0025, a[:, 1]], np.c_[b[:, 0], yb + .0025, b[:, 1]]]; n = len(q); f = np.array([t for i in range(n - 1) if min(ya[i], ya[i + 1], yb[i], yb[i + 1]) > .4 and abs(ya[i + 1] - ya[i]) < .08 for t in ((i, i + 1, n + i), (i + 1, n + i + 1, n + i))]).reshape(-1, 3)
        if len(f) and np.cross(v[f[0, 1]] - v[f[0, 0]], v[f[0, 2]] - v[f[0, 0]])[1] < 0: f = f[:, ::-1]
        if len(f): add(v, f, "dark"); add(v * [1, -1, 1], f[:, ::-1], "dark")
    if c["doors"][0] < 9:
        d = c["doors"]; b = c["belt"] - .01; s = c.get("sill", max(c.get("skirt", 0), .30) - .02); gap([(d[0], s), (d[0] + .02, s + (b - s) * .5), (d[1], b)]); gap([(d[2], s), (d[2], b)]); gap([(d[0], s), (d[3] if len(d) > 3 else d[2], s)])
        if len(d) > 3: gap([(d[3], s), (d[3] * .7 + d[4] * .3, s + (b - s) * .45), (d[4], b)])
    if name == "box": gap([(-.49, .80), (-.49, 2.67)]); gap([(-1.38, .80), (-1.38, 2.67)]); gap([(-1.38, 2.67), (-.49, 2.67)]); gap([(-1.38, .80), (-.49, .80)]); q = m.P[(m.P[:, 1] < .1) & (np.abs(m.P[:, 2] - 1.8) < .9), 0].min() - .004; add(np.float64([(q, e, h) for e, h in ((-.005, .75), (.005, .75), (.005, 3.2), (-.005, 3.2))]), [(0, 2, 1), (0, 3, 2)], "dark")
    side = T[np.isin(M, ["glass"]) == False]; C = V[side]                      # where the skin is at the middle of the front and the rear
    for s, h in ((1, c["plate"][0]), (-1, c["plate"][1])):
        q = C.reshape(-1, 3); k = (np.abs(q[:, 1]) < .27) & (np.abs(q[:, 2] - h) < .07); at = (q[k, 0] * s).max() * s + .008 * s; add(np.float64([[at, a * s, h + b] for a, b in ((-.26, -.055), (.26, -.055), (.26, .055), (-.26, .055))]), [(0, 1, 2), (0, 2, 3)], "plate")
    np.savez_compressed(f"{out}/{name}.npz", V=np.float32(V), F=np.int32(T), M=M, wheel=np.float64(c["wheel"])); return f"{name:<8} {len(T)} triangles " + " ".join(f"{k} {(M == k).sum()}" for k in np.unique(M))
if __name__ == "__main__":
    names = sys.argv[3:] or list(CARS)
    with Pool(min(6, len(names))) as pool:
        for s in pool.imap(make, [(n, sys.argv[1], sys.argv[2]) for n in names]): print(s, flush=True)
