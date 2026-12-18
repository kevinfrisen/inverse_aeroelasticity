# Standalone mesh generator from aerodynamic_mesh.jl (example call omitted).
# Original SHA-256: 7967d6e5deeb9a84805d58bc49947b1b35ca10bb62abe90d3f2bb7fd794bf9e4
using FerriteGmsh: Gmsh, gmsh, togrid

"""
    build_wing_mesh(; kwargs...)

Build a 3-D tetrahedral fluid mesh for a zero-thickness rectangular cantilever
wing and a flat wake. The wing root is attached to the tunnel wall at the
minimum y-coordinate. After generating a conforming mesh, Gmsh's `Crack`
plugin topologically cuts the volume along the combined PLATE-WAKE surface.

The generated Gmsh model contains the physical groups

    FLUID, PLATE, WAKE, PLATE_PLUS, PLATE_MINUS, WAKE_PLUS, WAKE_MINUS,
    CUT_PLUS, CUT_MINUS, CUT_OPEN_BOUNDARY, LEADING_EDGE, TRAILING_EDGE,
    WING_ROOT, WING_TIP, WAKE_OUTLET, INLET, OUTLET, GROUND, SKY,
    WALL, FARFIELD

`CUT_PLUS` is the union of the original PLATE and WAKE surface entities;
`CUT_MINUS` is their coincident, duplicated side. The adjacent tetrahedra use
different node numbers on the two sides, so an ordinary continuous Ferrite
potential field automatically obtains independent `phi+` and `phi-` DOFs. Do
not merge duplicate nodes after this function: that would heal the cut.
The leading edge and the complete span-tip edge remain joined, i.e. the two
traces intentionally use common nodes there.

All geometric arguments are in consistent user units.

The domain bounds are

    x = [-farfield_x_upstream, chord + farfield_x_downstream]
    y = [0, span + farfield_y]
    z = [-farfield_z, farfield_z]

The plate occupies `x = [0, chord]`, `y = [0, span]`, `z = 0`. The wake
extends from the trailing edge to the downstream x-boundary.

The returned named tuple contains the mesh filename, physical groups and
entity tags. Load the file separately with `FerriteGmsh.togrid`. For this
3-D domain FerriteGmsh translates 3-D physical groups
to cell sets and 2-D physical groups to facet sets. The named 1-D curve groups
remain available in the Gmsh model and `.msh` file, but are not automatically
translated to Ferrite sets.
"""
function build_wing_mesh(
    ;
    chord::Real = 1.0,
    span::Real = 4.0,
    farfield_x_upstream::Real = 3.0,
    farfield_x_downstream::Real = 8.0,
    farfield_y::Real = 4.0,
    farfield_z::Real = 4.0,
    h_near::Real = 0.10,
    h_far::Real = 0.50,
    refine_distance::Real = 1.0,
    filename::AbstractString = "wing_full_potential.msh",
    model_name::AbstractString = "full_potential_plate_wake",
    finalize_gmsh::Bool = true,
)
    chord > 0 || throw(ArgumentError("chord must be positive"))
    span > 0 || throw(ArgumentError("span must be positive"))
    farfield_x_upstream > 0 ||
        throw(ArgumentError("farfield_x_upstream must be positive"))
    farfield_x_downstream > 0 ||
        throw(ArgumentError("farfield_x_downstream must be positive"))
    farfield_y > 0 || throw(ArgumentError("farfield_y must be positive"))
    farfield_z > 0 || throw(ArgumentError("farfield_z must be positive"))
    0 < h_near <= h_far || throw(ArgumentError("require 0 < h_near <= h_far"))
    refine_distance > 0 || throw(ArgumentError("refine_distance must be positive"))

    # FerriteGmsh owns the Gmsh.jl integration used for both mesh generation
    # and conversion into a Ferrite Grid.
    owns_gmsh = Gmsh.initialize(; finalize_atexit = false)

    try
        gmsh.model.add(model_name)

        c = Float64(chord)
        b = Float64(span)
        Lu = Float64(farfield_x_upstream)
        Lw = Float64(farfield_x_downstream)
        Ry = Float64(farfield_y)
        Rz = Float64(farfield_z)

        # Coordinate convention:
        #   x : streamwise, LE at x=0 and TE at x=c
        #   y : spanwise, wing root at y=0 and tip at y=b
        #   z : plate/wake plane, z=0
        #
        # The wake reaches the downstream boundary. This is useful for a
        # potential-flow branch cut: do not impose one common Dirichlet phi on
        # the two outlet traces where the wake terminates.
        y_wall = 0.0
        y_max = b + Ry

        fluid = gmsh.model.occ.addBox(
            -Lu,
            y_wall,
            -Rz,
            Lu + c + Lw,
            y_max - y_wall,
            2Rz,
        )

        plate = gmsh.model.occ.addRectangle(0.0, y_wall, 0.0, c, b)
        wake  = gmsh.model.occ.addRectangle(c,   y_wall, 0.0, Lw, b)

        # General fuse / BooleanFragments. For mixed-dimensional entities Gmsh
        # embeds the resulting surfaces in the volume and makes the mesh
        # conformal to them. out_map corresponds to the inputs in the order
        # [fluid, plate, wake].
        _, out_map = gmsh.model.occ.fragment(
            [(3, fluid)],
            [(2, plate), (2, wake)],
        )
        gmsh.model.occ.synchronize()

        length(out_map) >= 3 || error("Unexpected Gmsh fragment map")

        fluid_tags = unique(Int(tag) for (dim, tag) in out_map[1] if dim == 3)
        plate_tags = unique(Int(tag) for (dim, tag) in out_map[2] if dim == 2)
        wake_tags  = unique(Int(tag) for (dim, tag) in out_map[3] if dim == 2)

        isempty(fluid_tags) && error("No FLUID volume found after fragment")
        isempty(plate_tags) && error("No PLATE surface found after fragment")
        isempty(wake_tags)  && error("No WAKE surface found after fragment")

        # The TE is the curve shared by the plate and wake surfaces. Using the
        # topology instead of a coordinate tolerance makes this robust after
        # OpenCASCADE has renumbered the entities.
        plate_boundary = gmsh.model.getBoundary(
            [(2, tag) for tag in plate_tags], false, false, false
        )
        wake_boundary = gmsh.model.getBoundary(
            [(2, tag) for tag in wake_tags], false, false, false
        )

        plate_curves = Set(Int(tag) for (dim, tag) in plate_boundary if dim == 1)
        wake_curves  = Set(Int(tag) for (dim, tag) in wake_boundary if dim == 1)
        trailing_edge_tags = sort!(collect(intersect(plate_curves, wake_curves)))

        isempty(trailing_edge_tags) && error(
            "PLATE and WAKE do not share a curve; trailing edge was not created conformally"
        )

        # The clamped/root edge is the plate curve lying on the rear tunnel
        # wall. Keep it as a named physical group for later boundary handling.
        coordinate_tolerance = 100 * eps(maximum(abs, (y_wall, y_max, c, b, Lw)))
        wing_root_tags = sort!([
            tag for tag in plate_curves
            if abs(gmsh.model.occ.getCenterOfMass(1, tag)[2] - y_wall) <=
               coordinate_tolerance
        ])
        isempty(wing_root_tags) && error(
            "No WING_ROOT curve found on the tunnel wall y=$y_wall"
        )

        leading_edge_tags = sort!([
            tag for tag in plate_curves
            if abs(gmsh.model.occ.getCenterOfMass(1, tag)[1]) <=
               coordinate_tolerance
        ])
        isempty(leading_edge_tags) && error("No LEADING_EDGE curve found at x=0")

        # Close both the plate-tip and wake-tip curves. For a lifting-surface
        # wake this also enforces a vanishing potential jump at the span tip.
        wing_tip_tags = sort!([
            tag for tag in union(plate_curves, wake_curves)
            if abs(gmsh.model.occ.getCenterOfMass(1, tag)[2] - b) <=
               coordinate_tolerance
        ])
        isempty(wing_tip_tags) && error("No WING_TIP curves found at y=$b")

        # Exterior boundary of the fluid volume. Embedded plate/wake surfaces
        # are not part of this topological boundary.
        outer_boundary = gmsh.model.getBoundary(
            [(3, tag) for tag in fluid_tags], true, false, false
        )
        outer_boundary_tags = sort!(unique(
            Int(tag) for (dim, tag) in outer_boundary if dim == 2
        ))
        x_inlet = -Lu
        x_outlet = c + Lw
        z_ground = -Rz
        z_sky = Rz

        # Split the exterior box into physically meaningful boundary groups.
        # Both spanwise sides are impermeable walls; INLET/OUTLET and
        # GROUND/SKY form the remaining four sides of the outer boundary.
        wall_tags = sort!([
            tag for tag in outer_boundary_tags
            if begin
                center = gmsh.model.occ.getCenterOfMass(2, tag)
                abs(center[2] - y_wall) <= coordinate_tolerance ||
                    abs(center[2] - y_max) <= coordinate_tolerance
            end
        ])
        inlet_tags = sort!([
            tag for tag in outer_boundary_tags
            if abs(gmsh.model.occ.getCenterOfMass(2, tag)[1] - x_inlet) <=
               coordinate_tolerance
        ])
        outlet_tags = sort!([
            tag for tag in outer_boundary_tags
            if abs(gmsh.model.occ.getCenterOfMass(2, tag)[1] - x_outlet) <=
               coordinate_tolerance
        ])
        ground_tags = sort!([
            tag for tag in outer_boundary_tags
            if abs(gmsh.model.occ.getCenterOfMass(2, tag)[3] - z_ground) <=
               coordinate_tolerance
        ])
        sky_tags = sort!([
            tag for tag in outer_boundary_tags
            if abs(gmsh.model.occ.getCenterOfMass(2, tag)[3] - z_sky) <=
               coordinate_tolerance
        ])

        isempty(wall_tags) && error(
            "No WALL surfaces found at y=$y_wall and y=$y_max"
        )
        isempty(inlet_tags) && error("No INLET surface found at x=$x_inlet")
        isempty(outlet_tags) && error("No OUTLET surface found at x=$x_outlet")
        isempty(ground_tags) && error("No GROUND surface found at z=$z_ground")
        isempty(sky_tags) && error("No SKY surface found at z=$z_sky")

        classified_outer_tags = sort!(unique(vcat(
            wall_tags,
            inlet_tags,
            outlet_tags,
            ground_tags,
            sky_tags,
        )))
        classified_outer_tags == outer_boundary_tags || error(
            "The exterior boundary could not be partitioned completely. " *
            "Classified $(length(classified_outer_tags)) of " *
            "$(length(outer_boundary_tags)) surface entities."
        )

        # Retain FARFIELD as the union of all open outer boundaries for
        # compatibility. WALL is deliberately excluded from this group.
        farfield_tags = sort!(unique(vcat(
            inlet_tags,
            outlet_tags,
            ground_tags,
            sky_tags,
        )))

        function add_physical(
            dim::Int, entity_tags::Vector{Int}, name::String; tag::Int = -1
        )
            physical_tag = gmsh.model.addPhysicalGroup(dim, entity_tags, tag)
            gmsh.model.setPhysicalName(dim, physical_tag, name)
            return Int(physical_tag)
        end

        # Use globally distinct numeric tags. Although Gmsh normally scopes
        # physical tags by dimension, the Crack plugin accepts bare numbers.
        fluid_physical = add_physical(3, collect(fluid_tags), "FLUID"; tag = 10)
        plate_physical = add_physical(2, collect(plate_tags), "PLATE"; tag = 20)
        wake_physical = add_physical(2, collect(wake_tags), "WAKE"; tag = 21)
        plate_plus_physical = add_physical(
            2, collect(plate_tags), "PLATE_PLUS"; tag = 24
        )
        wake_plus_physical = add_physical(
            2, collect(wake_tags), "WAKE_PLUS"; tag = 25
        )
        cut_plus_physical = add_physical(
            2,
            sort!(unique(vcat(collect(plate_tags), collect(wake_tags)))),
            "CUT_PLUS";
            tag = 22,
        )
        trailing_edge_physical = add_physical(
            1, trailing_edge_tags, "TRAILING_EDGE"; tag = 30
        )
        wing_root_physical = add_physical(
            1, wing_root_tags, "WING_ROOT"; tag = 31
        )
        leading_edge_physical = add_physical(
            1, leading_edge_tags, "LEADING_EDGE"; tag = 34
        )
        wing_tip_physical = add_physical(
            1, wing_tip_tags, "WING_TIP"; tag = 35
        )
        farfield_physical = add_physical(
            2, farfield_tags, "FARFIELD"; tag = 40
        )
        wall_physical = add_physical(2, wall_tags, "WALL"; tag = 41)
        inlet_physical = add_physical(2, inlet_tags, "INLET"; tag = 42)
        outlet_physical = add_physical(2, outlet_tags, "OUTLET"; tag = 43)
        ground_physical = add_physical(2, ground_tags, "GROUND"; tag = 44)
        sky_physical = add_physical(2, sky_tags, "SKY"; tag = 45)

        # Open only the root and downstream parts of the cut boundary. The
        # leading edge and complete span-tip edge are deliberately excluded,
        # so Crack retains common nodes and phi+ = phi- there.
        closed_cut_curves = union(
            Set(leading_edge_tags), Set(wing_tip_tags)
        )
        cut_open_boundary_tags = sort!(collect(
            setdiff(
                setdiff(union(plate_curves, wake_curves), trailing_edge_tags),
                closed_cut_curves,
            )
        ))
        isempty(cut_open_boundary_tags) && error(
            "The combined PLATE-WAKE cut has no exterior boundary"
        )
        cut_open_boundary_physical = add_physical(
            1,
            cut_open_boundary_tags,
            "CUT_OPEN_BOUNDARY";
            tag = 32,
        )

        # Keep the downstream wake edge separately named for outlet boundary
        # conditions, independently of its membership in CUT_OPEN_BOUNDARY.
        x_downstream = c + Lw
        wake_outlet_tags = sort!([
            tag for tag in setdiff(wake_curves, plate_curves)
            if abs(gmsh.model.occ.getCenterOfMass(1, tag)[1] - x_downstream) <=
               coordinate_tolerance
        ])
        isempty(wake_outlet_tags) && error(
            "No WAKE_OUTLET curve found at x=$x_downstream"
        )
        wake_outlet_physical = add_physical(
            1, wake_outlet_tags, "WAKE_OUTLET"; tag = 33
        )

        # Local refinement around the lifting surface and wake. Away from them
        # the target size transitions to h_far.
        distance = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(
            distance, "SurfacesList", Float64.(vcat(plate_tags, wake_tags))
        )

        threshold = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(threshold, "InField", distance)
        gmsh.model.mesh.field.setNumber(threshold, "SizeMin", Float64(h_near))
        gmsh.model.mesh.field.setNumber(threshold, "SizeMax", Float64(h_far))
        gmsh.model.mesh.field.setNumber(threshold, "DistMin", 0.0)
        gmsh.model.mesh.field.setNumber(
            threshold, "DistMax", Float64(refine_distance)
        )
        gmsh.model.mesh.field.setAsBackgroundMesh(threshold)

        gmsh.option.setNumber("Mesh.MeshSizeMin", Float64(h_near))
        gmsh.option.setNumber("Mesh.MeshSizeMax", Float64(h_far))

        # Delaunay/HXT support embedded surfaces. Leaving Algorithm3D at Gmsh's
        # default is generally robust; the important part is the conformal
        # embedded geometry created above.
        gmsh.model.mesh.generate(3)

        # Duplicate the complete PLATE-WAKE sheet in one operation. Cracking
        # both surfaces together is essential: the trailing edge is an
        # interior curve of the cut, so the two traces stay consistent there.
        cut_minus_physical = 23
        gmsh.plugin.setNumber("Crack", "Dimension", 2.0)
        gmsh.plugin.setNumber(
            "Crack", "PhysicalGroup", Float64(cut_plus_physical)
        )
        gmsh.plugin.setNumber(
            "Crack",
            "OpenBoundaryPhysicalGroup",
            Float64(cut_open_boundary_physical),
        )
        gmsh.plugin.setNumber(
            "Crack", "NewPhysicalGroup", Float64(cut_minus_physical)
        )
        gmsh.plugin.run("Crack")

        cut_minus_tags = sort!(Int.(
            gmsh.model.getEntitiesForPhysicalGroup(2, cut_minus_physical)
        ))
        isempty(cut_minus_tags) && error(
            "Crack did not create Physical Group $cut_minus_physical for CUT_MINUS"
        )

        # Crack creates one combined duplicated PLATE-WAKE surface. Split its
        # surface elements at x=c so plate pressure loads and wake conditions
        # can be assembled on separate minus-side Ferrite facet sets.
        length(cut_minus_tags) == 1 || error(
            "Expected one combined CUT_MINUS entity before splitting, got $(cut_minus_tags)"
        )
        plate_minus_entity = only(cut_minus_tags)
        wake_minus_entity = Int(gmsh.model.addDiscreteEntity(2))

        node_tags, node_coordinates, _ = gmsh.model.mesh.getNodes()
        node_x = Dict(
            UInt64(node_tags[i]) => node_coordinates[3i - 2]
            for i in eachindex(node_tags)
        )
        element_types, element_tag_blocks, node_tag_blocks =
            gmsh.model.mesh.getElements(2, plate_minus_entity)

        plate_element_count = 0
        wake_element_count = 0
        for (element_type, element_tags, connectivity) in zip(
            element_types, element_tag_blocks, node_tag_blocks
        )
            properties = gmsh.model.mesh.getElementProperties(element_type)
            element_name = properties[1]
            nodes_per_element = Int(properties[4])
            element_name == "Triangle 3" || error(
                "Unsupported CUT_MINUS element type $element_name"
            )

            element_nodes = reshape(UInt64.(connectivity), nodes_per_element, :)
            wake_indices = Int[]
            for element_index in axes(element_nodes, 2)
                centroid_x = sum(
                    node_x[node] for node in view(element_nodes, :, element_index)
                ) / nodes_per_element
                centroid_x > c && push!(wake_indices, element_index)
            end
            plate_element_count += length(element_tags) - length(wake_indices)
            wake_element_count += length(wake_indices)

            isempty(wake_indices) && continue
            wake_element_tags = UInt64.(element_tags[wake_indices])
            wake_connectivity = vec(element_nodes[:, wake_indices])
            gmsh.model.mesh.removeElements(
                2, plate_minus_entity, wake_element_tags
            )
            gmsh.model.mesh.addElementsByType(
                wake_minus_entity,
                element_type,
                wake_element_tags,
                wake_connectivity,
            )
        end
        plate_element_count > 0 || error("PLATE_MINUS contains no triangles")
        wake_element_count > 0 || error("WAKE_MINUS contains no triangles")

        plate_minus_tags = [plate_minus_entity]
        wake_minus_tags = [wake_minus_entity]
        cut_minus_tags = [plate_minus_entity, wake_minus_entity]

        # Rebuild the group created by Crack so it contains both split entities.
        gmsh.model.removePhysicalGroups([(2, cut_minus_physical)])
        add_physical(
            2, cut_minus_tags, "CUT_MINUS"; tag = cut_minus_physical
        )

        # Crack copies the selected surface's physical memberships to the new
        # discrete entity. Recreate the original groups so CUT_PLUS contains
        # only the original lip and CUT_MINUS only the duplicated lip.
        for (physical_tag, entity_tags, name) in (
            (plate_physical, collect(plate_tags), "PLATE"),
            (wake_physical, collect(wake_tags), "WAKE"),
            (plate_plus_physical, collect(plate_tags), "PLATE_PLUS"),
            (wake_plus_physical, collect(wake_tags), "WAKE_PLUS"),
            (
                cut_plus_physical,
                sort!(unique(vcat(collect(plate_tags), collect(wake_tags)))),
                "CUT_PLUS",
            ),
            (farfield_physical, farfield_tags, "FARFIELD"),
            (wall_physical, wall_tags, "WALL"),
            (inlet_physical, inlet_tags, "INLET"),
            (outlet_physical, outlet_tags, "OUTLET"),
            (ground_physical, ground_tags, "GROUND"),
            (sky_physical, sky_tags, "SKY"),
        )
            gmsh.model.removePhysicalGroups([(2, physical_tag)])
            add_physical(2, entity_tags, name; tag = physical_tag)
        end
        gmsh.model.mesh.reclassifyNodes()
        plate_minus_physical = add_physical(
            2, plate_minus_tags, "PLATE_MINUS"; tag = 26
        )
        wake_minus_physical = add_physical(
            2, wake_minus_tags, "WAKE_MINUS"; tag = 27
        )

        physical = (
            fluid = fluid_physical,
            plate = plate_physical,
            wake = wake_physical,
            plate_plus = plate_plus_physical,
            plate_minus = plate_minus_physical,
            wake_plus = wake_plus_physical,
            wake_minus = wake_minus_physical,
            cut_plus = cut_plus_physical,
            cut_minus = cut_minus_physical,
            leading_edge = leading_edge_physical,
            trailing_edge = trailing_edge_physical,
            wing_root = wing_root_physical,
            wing_tip = wing_tip_physical,
            cut_open_boundary = cut_open_boundary_physical,
            wake_outlet = wake_outlet_physical,
            inlet = inlet_physical,
            outlet = outlet_physical,
            ground = ground_physical,
            sky = sky_physical,
            wall = wall_physical,
            farfield = farfield_physical,
        )

        # Coincident nodes are intentional here. Suppress only the thousands
        # of duplicate-node warnings emitted while writing the cracked mesh.
        old_verbosity = gmsh.option.getNumber("General.Verbosity")
        try
            gmsh.option.setNumber("General.Verbosity", 2.0)
            gmsh.write(filename)
        finally
            gmsh.option.setNumber("General.Verbosity", old_verbosity)
        end


        return (
            filename = String(filename),
            physical = physical,
            entities = (
                fluid = collect(fluid_tags),
                plate = collect(plate_tags),
                wake = collect(wake_tags),
                plate_minus = plate_minus_tags,
                wake_minus = wake_minus_tags,
                cut_minus = cut_minus_tags,
                leading_edge = leading_edge_tags,
                trailing_edge = trailing_edge_tags,
                wing_root = wing_root_tags,
                wing_tip = wing_tip_tags,
                cut_open_boundary = cut_open_boundary_tags,
                wake_outlet = wake_outlet_tags,
                inlet = inlet_tags,
                outlet = outlet_tags,
                ground = ground_tags,
                sky = sky_tags,
                wall = wall_tags,
                farfield = farfield_tags,
            ),
        )
    finally
        if finalize_gmsh && owns_gmsh && gmsh.isInitialized() != 0
            Gmsh.finalize()
        end
    end
end
