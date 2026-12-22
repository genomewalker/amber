# Some fixtures use assert even when testing a Release build.
function(amber_fixture name source)
    add_executable(check_${name} ${source} ${ARGN})
    target_compile_options(check_${name} PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/UNDEBUG>
        $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-UNDEBUG>)
    target_link_libraries(check_${name} PRIVATE OpenMP::OpenMP_CXX Eigen3::Eigen)
    add_test(NAME ${name} COMMAND check_${name})
endfunction()

amber_fixture(edge_mismatch edge_mismatch/edge_mismatch_fixture.cpp)
amber_fixture(molecule_end molecule_end/molecule_end_fixture.cpp)
amber_fixture(cluster_retention retain/fixture.cpp)
amber_fixture(genotype_likelihood check_genotype_likelihood.cpp)
amber_fixture(oxidation_emission check_oxidation_emission.cpp)
amber_fixture(pooled_consensus_recovery check_pool_recovery.cpp)
amber_fixture(independent_damage check_independent_damage.cpp)
amber_fixture(interior_profile check_interior_profile.cpp
    ../src/algorithms/damage_profile.cpp)
target_link_libraries(check_interior_profile PRIVATE ${HTSLIB_LIBRARIES} z)

add_test(NAME explicit_replicates COMMAND amber deconvolve
    --contigs test.fa --bam-list test.tsv --output unused
    --min-zp 0.9 --pair-ends --consensus-channel all --consensus-min-depth 3
    --replicate-report --replicate-min-shared 10 --replicate-max-discordance 0.01)
set_tests_properties(explicit_replicates PROPERTIES
    PASS_REGULAR_EXPRESSION "--replicate-report requires --replicate-samples")

if(AMBER_USE_TORCH)
    add_test(NAME bin_help COMMAND amber bin --help)
    set_tests_properties(bin_help PROPERTIES PASS_REGULAR_EXPRESSION "--edge-mismatch-penalty")
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_executable(check_short_unitigs short_unitigs/fixture_driver.cpp
            ../src/bin2/io/short_unitig_placement.cpp)
        target_link_libraries(check_short_unitigs PRIVATE OpenSSL::Crypto)
        add_test(NAME short_unitigs COMMAND ${Python3_EXECUTABLE} -E
            ${CMAKE_CURRENT_SOURCE_DIR}/short_unitigs/check.py $<TARGET_FILE:check_short_unitigs>)
    endif()
endif()

# The CLI works in CPU-only builds. pysam is a test dependency only.
find_package(Python3 QUIET COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    execute_process(COMMAND ${Python3_EXECUTABLE} -E -c "import pysam"
        RESULT_VARIABLE pysam_status ERROR_QUIET)
    if(pysam_status EQUAL 0)
        add_test(NAME reassign COMMAND ${Python3_EXECUTABLE} -E
            ${CMAKE_CURRENT_SOURCE_DIR}/reassign_parity.py $<TARGET_FILE:amber>)
    endif()
endif()
