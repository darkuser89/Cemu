# Keep editable catalogs in the source tree and generated catalogs in the build tree.
option(BUILD_TRANSLATIONS "Compile and package gettext translation catalogs" ON)
if(NOT BUILD_TRANSLATIONS)
    return()
endif()

find_program(CEMU_MSGFMT_EXECUTABLE NAMES msgfmt REQUIRED)
file(GLOB translation_sources CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/bin/resources/*/cemu.po")
if(MACOS_BUNDLE)
    set(translation_destination "$<TARGET_BUNDLE_DIR:CemuBin>/Contents/SharedSupport/resources")
else()
    set(translation_destination "$<TARGET_FILE_DIR:CemuBin>/resources")
endif()

set(translation_catalogs)
set(translation_copy_commands)
foreach(source IN LISTS translation_sources)
    get_filename_component(language_directory "${source}" DIRECTORY)
    get_filename_component(language "${language_directory}" NAME)
    set(catalog "${CMAKE_BINARY_DIR}/translations/${language}/cemu.mo")
    add_custom_command(OUTPUT "${catalog}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/translations/${language}"
        COMMAND "${CEMU_MSGFMT_EXECUTABLE}" --check-format -o "${catalog}" "${source}"
        DEPENDS "${source}"
        VERBATIM)
    list(APPEND translation_catalogs "${catalog}")
    list(APPEND translation_copy_commands
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${translation_destination}/${language}"
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${catalog}" "${translation_destination}/${language}/cemu.mo")
endforeach()

# Run after the executable's resource copy, including when only a PO file changed.
add_custom_target(CemuTranslations ALL
    ${translation_copy_commands}
    DEPENDS CemuBin ${translation_catalogs}
    VERBATIM)
